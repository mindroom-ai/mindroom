"""A Codex login failover is communicated once, only in the foreground conversation."""
# ruff: noqa: D103

from __future__ import annotations

import asyncio
from dataclasses import replace
from functools import partial
from itertools import count
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import nio
import pytest

from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.approval import ApprovalRuleConfig
from mindroom.config.models import ModelConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.dispatch_source import SILENT_SCHEDULE_SOURCE_KIND
from mindroom.error_handling import describe_reply_error
from mindroom.event_journal.approval_calls import CallKey
from mindroom.event_journal.approval_cards import ApprovalDecisionMetadata
from mindroom.llm.errors import ProviderError, RateLimited
from mindroom.llm.provider import ModelRequest, ModelSelected
from mindroom.message_target import MessageTarget
from mindroom.participation import ParticipationDecision
from mindroom.providers.login_notices import (
    FallbackLoginNotice,
    disconnected_notice_sent,
    format_fallback_login_notice,
    mark_disconnected_notice_sent,
    reset_disconnected_notice,
)
from mindroom.providers.openai.codex_auth import login_required_error
from mindroom.providers.pipeline.fallback import ChainModel, fallback_stream
from mindroom.providers.pipeline.wrapped import WrappedProvider
from mindroom.reply_lifecycle import SpanOutcome
from mindroom.response_sources import Owned
from mindroom.response_turn import CompletedAttempt, TurnResume, TurnSinks
from mindroom.run_metadata_keys import MATRIX_RESPONSE_EVENT_ID_METADATA_KEY
from mindroom.runtime_shutdown import CONFIG_RELOAD_SHUTDOWN, ShutdownBudget
from mindroom.turn_origin import TurnIntent, classify_turn_origin
from tests.bot_helpers import (
    _configured_team_test_config,
    _configured_team_user,
    _make_matrix_client_mock,
    _noop_typing_indicator,
    make_test_agent_bot,
    unique_room_send_responses,
    unwrap_extracted_collaborator,
)
from tests.fakes.scripted_model import Await, ScriptedModel, answer, calls, tool_call
from tests.response_attempt_helpers import install_direct_response_admission
from tests.response_runner_helpers import _bot, _plain_request, _target
from tests.runtime_fixture_helpers import runtime_paths_for
from tests.scripted_agent_helpers import stored_runs
from tests.support.turn_deps import install_runtime_journal_support
from tests.support.turn_mocks import install_model_providers, patch_response_runner_module
from tests.team_turn_helpers import delegate
from tests.test_response_turn import _collect_turn, _model_switch_execution, _streamed

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any
    from unittest.mock import MagicMock

    from mindroom.event_journal.approval_continuations import ApprovalContinuation
    from mindroom.llm.provider import ModelProvider


def _model(error: ProviderError, *, turns: int = 1, connection: str | None = None) -> WrappedProvider:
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
            connection=connection,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("login_required", [True, False])
async def test_pipeline_marks_login_failover_only(login_required: bool) -> None:
    error = login_required_error() if login_required else RateLimited("wait", provider="codex")
    events = [event async for event in _model(error, connection="work").stream(ModelRequest(messages=()))]
    selected = [event for event in events if isinstance(event, ModelSelected)]
    assert [item.model_name for item in selected] == ["codex-primary", "backup"]
    assert selected[-1].login_required_provider == ("codex" if login_required else None)
    assert selected[-1].login_required_connection == ("work" if login_required else None)


def test_disconnected_episode_and_terminal_copy(tmp_path: Path) -> None:
    alias = tmp_path / ".." / tmp_path.name
    for user in ("@alice:localhost", "@bob:localhost"):
        assert not disconnected_notice_sent(tmp_path, user, "codex")
        mark_disconnected_notice_sent(alias, user, "codex")
        assert disconnected_notice_sent(tmp_path, user, "codex")
        assert disconnected_notice_sent(alias, user, "codex")
    reset_disconnected_notice(alias, "@alice:localhost", "codex")
    assert not disconnected_notice_sent(tmp_path, "@alice:localhost", "codex")
    assert disconnected_notice_sent(tmp_path, "@bob:localhost", "codex")
    error = login_required_error()
    info = describe_reply_error(error)
    assert (info.title, info.summary) == (
        "Codex sign-in required",
        "Connect your Codex account in MindRoom Connections, then retry.",
    )
    paths = resolve_runtime_paths(storage_path=tmp_path, process_env={"MINDROOM_PUBLIC_URL": "https://example.org/"})
    assert "https://example.org/connections/#model-accounts" in describe_reply_error(error, runtime_paths=paths).summary


@pytest.mark.parametrize(
    ("label", "provider", "expected_label"),
    [
        ("Astra", "openai", "Astra (OpenAI)"),
        ("Sonnet", "anthropic", "Sonnet (Anthropic)"),
        ("Astra (OpenRouter)", "openrouter", "Astra (OpenRouter)"),
        ("Astra (openrouter)", "openrouter", "Astra (openrouter)"),
        ("Astra", None, "Astra"),
        ("Astra", "  ", "Astra"),
    ],
)
def test_fallback_login_notice_names_provider(label: str, provider: str | None, expected_label: str) -> None:
    notice = format_fallback_login_notice(
        FallbackLoginNotice("codex", "backup"),
        fallback_label=label,
        fallback_provider=provider,
        connections_url=None,
    )
    assert notice == (
        f"Codex isn't connected for your account, so I used {expected_label} for this reply. "
        "Open your MindRoom Connections page to connect Codex for future replies."
    )


def test_named_codex_fallback_notice_hides_disconnected_connection() -> None:
    notice = format_fallback_login_notice(
        FallbackLoginNotice("codex", "personal", connection="work"),
        fallback_label="Sol (Personal)",
        fallback_provider="codex",
        connections_url="https://example.org/connections/#model-accounts",
    )
    assert notice == (
        "The requested Codex sign-in isn't connected for your account, "
        "so I used Sol (Personal) (OpenAI Codex) for this reply. "
        "[Connect Codex](https://example.org/connections/#model-accounts) for future replies."
    )
    assert "work" not in notice.casefold()


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [False, True], ids=["model-switch", "empty-retry"])
async def test_same_turn_retry_preserves_login_fallback(*, empty: bool) -> None:
    fallback = FallbackLoginNotice("codex", "backup")
    spent = CompletedAttempt(
        is_empty=empty,
        tool_executions=() if empty else (_model_switch_execution("after-toolcall"),),
        login_fallback=fallback,
    )
    final = CompletedAttempt(response_text="final answer")
    completed: list[CompletedAttempt] = []
    chunks = await _collect_turn(
        _streamed(AsyncMock(return_value=final)),
        sinks=TurnSinks(on_completed=completed.append),
        resume=TurnResume(attempt=spent),
    )
    assert chunks == ["notice:final answer"]
    assert completed == [replace(final, login_fallback=fallback)]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("configured_fallback", [False, True], ids=["unconfigured-fallback", "configured-fallback"])
async def test_visible_human_reply_posts_notice_once_until_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
    *,
    configured_fallback: bool,
) -> None:
    bot = _bot(tmp_path)
    if configured_fallback:
        bot.config.models["backup"] = ModelConfig(provider="openai", id="gpt-6.3-astra", display_name="Astra")
    runner = unwrap_extracted_collaborator(bot._response_runner)
    paths = runner.deps.runtime_paths
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    install_model_providers(monkeypatch, {"default": _model(login_required_error(), turns=7)})
    with patch_response_runner_module(
        typing_indicator=_noop_typing_indicator,
        should_use_streaming=AsyncMock(return_value=streaming),
        create_participation_decider=lambda *_args, **_kwargs: AsyncMock(
            return_value=ParticipationDecision(action="respond", reason="approved fixture"),
        ),
    ):
        for index in range(7):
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
            if index == 3:
                envelope = request.response_envelope
                origin = classify_turn_origin(
                    transport_sender_id="@router:localhost",
                    requester_id=request.user_id,
                    sender_entity_name="router",
                    requester_entity_name=None,
                    source_kind=envelope.origin.source_kind,
                    original_sender=request.user_id,
                    trusted_user_relay=True,
                    routed=True,
                    automation_origin="scheduled_task",
                )
                assert origin.intent is TurnIntent.ROUTER_HANDOFF
                assert origin.may_answer_interactive_prompt
                assert not request.allows_no_report
                request = replace(request, response_envelope=replace(envelope, origin=origin))
            if index == 6:
                reset_disconnected_notice(paths.storage_root, "@user:localhost", "codex")
            sent_before = len(bot.client.room_send.await_args_list)
            await runner.generate_response(request)
            assert await wait_for_background_tasks(2)
            if index == 3:
                assert any(
                    "The fallback answered." in call.kwargs["content"]["body"]
                    for call in bot.client.room_send.await_args_list[sent_before:]
                )
            notices = _notices(bot.client)
            assert len(notices) == (0, 0, 0, 0, 1, 1, 2)[index]
            assert disconnected_notice_sent(paths.storage_root, "@user:localhost", "codex") == (index >= 4)
    fallback_label = "Astra (OpenAI)" if configured_fallback else "backup"
    for notice in notices:
        assert f"I used {fallback_label} for this reply." in notice


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "openai_base_url", "expected_label"),
    [
        pytest.param(
            ModelConfig(
                provider="openai",
                id="orcarouter/auto",
                extra_kwargs={"base_url": "https://api.orcarouter.ai/v1"},
            ),
            None,
            "orcarouter/auto",
            id="authored-base-url",
        ),
        pytest.param(
            ModelConfig(provider="openai", id="gpt-6.3-astra", display_name="Astra"),
            "http://localhost:8080/v1",
            "Astra",
            id="env-base-url",
        ),
        pytest.param(
            ModelConfig(provider="ollama", id="qwen3.8:27b", host="http://localhost:11434", display_name="Qwen"),
            None,
            "Qwen (Ollama)",
            id="ollama-host",
        ),
    ],
)
async def test_notice_attributes_fallback_provider_by_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: ModelConfig,
    openai_base_url: str | None,
    expected_label: str,
) -> None:
    if openai_base_url is not None:
        (tmp_path / ".env").write_text(f"OPENAI_BASE_URL={openai_base_url}\n", encoding="utf-8")
    bot = _bot(tmp_path)
    bot.config.models["backup"] = model
    runner = unwrap_extracted_collaborator(bot._response_runner)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    install_model_providers(monkeypatch, {"default": _model(login_required_error())})
    with patch_response_runner_module(typing_indicator=_noop_typing_indicator):
        await runner.generate_response(_plain_request(_target()))
        assert await wait_for_background_tasks(2)
    [notice] = _notices(bot.client)
    assert f"I used {expected_label} for this reply." in notice


def _notices(client: MagicMock) -> list[str]:
    return [
        call.kwargs["content"]["body"]
        for call in client.room_send.await_args_list
        if call.kwargs["content"].get("msgtype") == "m.notice"
        and "Codex isn't connected" in call.kwargs["content"]["body"]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True], ids=["cancel-stalled-send", "failed-send"])
async def test_notice_is_detached_from_reply_settlement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fail: bool,
) -> None:
    bot = _bot(tmp_path)
    runner = unwrap_extracted_collaborator(bot._response_runner)
    assert bot.client is not None
    target = _target()
    started, stopped = asyncio.Event(), asyncio.Event()
    blocked: asyncio.Future[None] = asyncio.Future()
    event_ids = count()

    async def room_send(**kwargs: Any) -> nio.RoomSendResponse:  # noqa: ANN401
        if kwargs["content"].get("msgtype") == "m.notice" and "Codex isn't connected" in kwargs["content"]["body"]:
            started.set()
            try:
                if fail:
                    msg = "notice transport failed"
                    raise OSError(msg)
                await blocked
            finally:
                stopped.set()
        return nio.RoomSendResponse(event_id=f"$response-{next(event_ids)}", room_id=kwargs["room_id"])

    bot.client.room_send.side_effect = room_send

    async def close_client() -> None:
        assert stopped.is_set(), "the notice must stop before its Matrix client closes"

    bot.client.close.side_effect = close_client
    install_model_providers(monkeypatch, {"default": _model(login_required_error())})
    with (
        patch.object(
            runner.deps.delivery_gateway.deps.response_hooks,
            "_emit_after_response",
            new=AsyncMock(),
        ) as after,
        patch_response_runner_module(
            typing_indicator=_noop_typing_indicator,
            should_use_streaming=AsyncMock(return_value=False),
        ),
    ):
        async with asyncio.timeout(5):
            assert await runner.generate_response(_plain_request(target)) == Owned()
            await started.wait()
        after.assert_awaited_once()
        assert not runner.lifecycle_coordinator.is_conversation_busy(target.room_id, target.resolved_thread_id)
        try:
            if fail:
                assert await wait_for_background_tasks(2, owner=runner.deps.runtime)
            else:
                bot._sync_shutdown_budget = ShutdownBudget.start(0)
                await bot.stop(shutdown_intent=CONFIG_RELOAD_SHUTDOWN)
                bot.client.close.assert_awaited_once()
            assert stopped.is_set()
        finally:
            if not stopped.is_set():
                blocked.cancel()
                await wait_for_background_tasks(2)

    assert not disconnected_notice_sent(runner.deps.runtime_paths.storage_root, "@user:localhost", "codex")

    store = runner.deps.replies.store
    reply = await store.replies.for_sources(("$event",))
    assert reply is not None
    assert reply.event_id is not None
    assert (await store.replies.spans(reply.reply_id))[-1].outcome is SpanOutcome.COMPLETED
    [run] = stored_runs(bot.config, runner.deps.runtime_paths, target.session_id)
    assert (run.metadata or {})[MATRIX_RESPONSE_EVENT_ID_METADATA_KEY] == reply.event_id


@pytest.mark.asyncio
@pytest.mark.parametrize("leader_fallback", [True, False], ids=["leader", "delegated-member-only"])
async def test_configured_team_only_notifies_for_its_leader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leader_fallback: bool,
) -> None:
    config = _configured_team_test_config(tmp_path)
    config.memory.backend = "none"
    config.models["member"] = config.models["default"]
    config.agents["general"].model = "member"
    paths = runtime_paths_for(config)
    bot = make_test_agent_bot(_configured_team_user(config, paths), config, paths, rooms=["!test:localhost"])
    install_direct_response_admission(bot)
    install_runtime_journal_support(bot)
    bot.client = _make_matrix_client_mock()
    unique_room_send_responses(bot.client)
    backup = _model(login_required_error())
    leader = backup if leader_fallback else ScriptedModel([delegate("delegate", "general", "Answer."), answer("Done.")])
    install_model_providers(monkeypatch, {"default": leader, "member": backup})
    request = _plain_request(
        MessageTarget.resolve(room_id="!test:localhost", thread_id=None, reply_to_event_id="$event", room_mode=True),
    )
    request = replace(request, response_envelope=replace(request.response_envelope, agent_name=bot.agent_name))
    runner = unwrap_extracted_collaborator(bot._response_runner)
    with patch_response_runner_module(
        typing_indicator=_noop_typing_indicator,
        should_use_streaming=AsyncMock(return_value=False),
    ):
        assert (
            await runner.generate_team_response_helper(request, member_names=["general"], team_mode="coordinate")
            == Owned()
        )
        assert await wait_for_background_tasks(2)
    assert len(_notices(bot.client)) == int(leader_fallback)
    assert any(
        "The fallback answered." in call.kwargs["content"]["body"] for call in bot.client.room_send.await_args_list
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("participation", [False, True], ids=["foreground", "participation"])
async def test_native_approval_resume_notifies_only_in_foreground(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    participation: bool,
) -> None:
    bot = _bot(tmp_path)
    bot.config.agents["general"].tools = ["calculator"]
    bot.config.background_tool_jobs.enabled = False
    bot.config.tool_approval.rules = [ApprovalRuleConfig(match="calculate", action="require_approval")]
    runner = unwrap_extracted_collaborator(bot._response_runner)
    assert bot.client is not None
    unique_room_send_responses(bot.client)
    providers: dict[str, ModelProvider] = {
        "default": ScriptedModel([calls(tool_call("calculate", "sum", action="add", a=2, b=3))]),
    }
    install_model_providers(monkeypatch, providers)
    request = _plain_request(_target())
    if participation:
        request = replace(request, participation=ParticipationConfig())
    approvals = runner.deps.approval_store

    async def publish_cards(continuation: ApprovalContinuation, *_args: object, **_kwargs: object) -> None:
        assert (
            await approvals.activate_approval_continuation(
                continuation.approval_id,
                expected_generation=continuation.generation,
            )
            is not None
        )

    with (
        patch("mindroom.approval.response._publish_cards", new=publish_cards),
        patch_response_runner_module(
            typing_indicator=_noop_typing_indicator,
            should_use_streaming=AsyncMock(return_value=False),
            create_participation_decider=lambda *_args, **_kwargs: AsyncMock(
                return_value=ParticipationDecision(action="respond", reason="approved fixture"),
            ),
        ),
    ):
        await runner.generate_response(request)
        continuation = await approvals.approval_continuation_for_source("$event")
        assert continuation is not None
        assert continuation.participation_turn == participation
        [call] = continuation.calls
        decision = await approvals.resolve_approval_call(
            CallKey(continuation.approval_id, continuation.generation, call.tool_call_id),
            requested_status="approved",
            reason=None,
            metadata=ApprovalDecisionMetadata(resolved_by="@user:localhost"),
        )
        assert decision.continuation_ready
        await bot._take_over_replies()
        providers["default"] = _model(login_required_error())
        await runner._resume_approval_source("$event")
        assert await wait_for_background_tasks(2)
    assert await approvals.approval_continuation_for_source("$event") is None
    assert len(_notices(bot.client)) == (0 if participation else 1)
    assert any(
        "The fallback answered." in call.kwargs["content"]["body"] for call in bot.client.room_send.await_args_list
    )

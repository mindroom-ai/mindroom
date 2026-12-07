"""Mock installers and test data builders for turns and responses."""

from collections.abc import (
    Awaitable,
    Callable,
    Generator,
    Mapping,
)
from contextlib import ExitStack, contextmanager
from itertools import count
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import nio
import pytest

import mindroom.approval.continuation_runner as continuation_runner_module
import mindroom.reply_turn.locked_turn as locked_turn_module
import mindroom.reply_turn.request as reply_request_module
import mindroom.response_runner as response_runner_module
from mindroom import ai as mindroom_ai
from mindroom.active_runs import ActiveRunPublisher
from mindroom.bot import AgentBot
from mindroom.coalescing.gate import CoalescingDrainResult
from mindroom.config.ai_policy import AIPurpose
from mindroom.config.main import Config
from mindroom.constants import RuntimePaths
from mindroom.delivery_gateway import EditTextRequest, FinalDeliveryRequest, SendTextRequest
from mindroom.dispatch_source import ScheduledHistoryBudget
from mindroom.event_journal import turn_rows
from mindroom.final_delivery import Completed, Failed, FailureCause, FinalDeliveryOutcome
from mindroom.hooks.types import EnrichmentItem
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.personal_room_lifecycle import PersonalRoomLifecycle
from mindroom.providers import registry as provider_registry
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_sources import Owned, SourceFate, Unclaimed
from mindroom.response_turn import CompletedAttempt, ResponseTurnContext
from mindroom.steward_duties import StewardDuties
from tests.runtime_fixture_helpers import (
    runtime_paths_for,
)
from tests.support.delivery import _outcome
from tests.support.turn_deps import (
    RuntimeBot,
    replace_response_runner_deps,
    replace_turn_deps,
    unwrap_extracted_collaborator,
    wrap_extracted_collaborators,
)

if TYPE_CHECKING:
    from mindroom.llm.provider import ModelProvider
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity


_REAL_BUILD_MODEL_PROVIDER = provider_registry.build_model_provider


_VISIBLE_MESSAGE_IDS = count(1)


def create_mock_room(
    room_id: str = "!test:localhost",
    agents: list[str] | None = None,
    config: Config | None = None,
) -> MagicMock:
    """Create a mock room with specified agents."""
    room = MagicMock()
    room.room_id = room_id
    if agents:
        domain = config.get_domain(runtime_paths_for(config)) if config is not None else "localhost"
        user_ids = [f"@mindroom_{agent}:{domain}" for agent in agents]
        room.users = {user_id: nio.MatrixUser(user_id) for user_id in user_ids}
    else:
        room.users = {}
    return room


def completing(respond: Callable[..., Awaitable[str]]) -> Callable[..., Awaitable[mindroom_ai.TurnResult]]:
    """Return an ``ai_response`` stand-in that answers as ``respond`` does, in a turn that completed.

    A blocking caller reads a turn that holds no completed attempt as failed, so a bare ``TurnResult`` is a failed turn.
    """

    async def complete(*args: object, **kwargs: object) -> mindroom_ai.TurnResult:
        text = await respond(*args, **kwargs)
        return mindroom_ai.TurnResult(
            text=text,
            completed=CompletedAttempt(replayable_text=text, has_visible_content=bool(text)),
        )

    return complete


def completed_ai_response_mock(**kwargs: object) -> AsyncMock:
    """Return an ``AsyncMock`` ``ai_response`` whose turn completes with its ``return_value``."""
    mock = AsyncMock(**kwargs)

    async def respond(*_args: object, **_kwargs: object) -> str:
        return mock.return_value

    mock.side_effect = completing(respond)
    return mock


def make_turn_context(
    entity_label: str = "test_agent",
    *,
    session_id: str | None = "test_session",
    run_id: str | None = None,
    correlation_id: str = "corr-test",
    reply_to_event_id: str | None = None,
    room_id: str | None = None,
    thread_id: str | None = None,
    requester_id: str | None = None,
    matrix_run_metadata: dict[str, Any] | None = None,
    active_event_ids: frozenset[str] = frozenset(),
    transient_enrichment_items: tuple[EnrichmentItem, ...] = (),
    system_enrichment_items: tuple[EnrichmentItem, ...] = (),
    scheduled_history_budget: ScheduledHistoryBudget | None = None,
) -> ResponseTurnContext:
    """Build one response-turn context with test defaults."""
    return ResponseTurnContext(
        entity_label=entity_label,
        session_id=session_id,
        run_id=run_id,
        correlation_id=correlation_id,
        reply_to_event_id=reply_to_event_id,
        room_id=room_id,
        thread_id=thread_id,
        requester_id=requester_id,
        matrix_run_metadata=matrix_run_metadata,
        active_event_ids=active_event_ids,
        transient_enrichment_items=transient_enrichment_items,
        system_enrichment_items=system_enrichment_items,
        scheduled_history_budget=scheduled_history_budget,
    )


def make_visible_message(
    *,
    sender: str = "@user:localhost",
    body: str = "",
    event_id: str | None = None,
    timestamp: int = 0,
    content: dict[str, object] | None = None,
    thread_id: str | None = None,
    room_id: str | None = None,
) -> ResolvedVisibleMessage:
    """Build one typed visible message for thread/history tests."""
    resolved_content = dict(content) if isinstance(content, dict) else {}
    if "body" not in resolved_content and body:
        resolved_content["body"] = body
    return ResolvedVisibleMessage.synthetic(
        sender=sender,
        body=body,
        event_id=event_id or f"$visible-{next(_VISIBLE_MESSAGE_IDS)}",
        timestamp=timestamp,
        content=resolved_content or None,
        thread_id=thread_id,
        room_id=room_id,
    )


@contextmanager
def patch_response_runner_module(**changes: object) -> Generator[None]:
    """Patch module-level response runner seams on the real current owners.

    A seam is patched in every reply module that imports it, so a resumed approval sees the replacement too.
    """
    with ExitStack() as stack:
        for name, replacement in changes.items():
            if name == "apply_post_response_effects":
                module_names = ["mindroom.response_lifecycle"]
            else:
                module_names = [
                    module.__name__
                    for module in (
                        response_runner_module,
                        reply_request_module,
                        locked_turn_module,
                        continuation_runner_module,
                    )
                    if name in vars(module)
                ]
            for module_name in module_names:
                stack.enter_context(patch(f"{module_name}.{name}", new=replacement))
        yield


def install_personal_room_shutdown_mock(bot: AgentBot) -> None:
    """Install lifecycle cancellation for partial shutdown fixtures through one seam, with idle steward duties."""
    bot._personal_room_lifecycle = MagicMock(spec=PersonalRoomLifecycle)
    bot.steward_duties = MagicMock(spec=StewardDuties)
    bot._active_runs = ActiveRunPublisher(get_client=lambda: bot.client, user_id="@bot:localhost")


def install_shutdown_drain_mocks(
    bot: RuntimeBot,
    *,
    coalescing_drain_result: CoalescingDrainResult,
    responses_drained: bool,
    response_recovery_complete: bool,
) -> None:
    """Install exact shutdown drain outcomes through stable collaborator seams."""
    wrap_extracted_collaborators(bot, "_coalescing_gate")
    bot._coalescing_gate.drain_all = AsyncMock(
        return_value=coalescing_drain_result,
    )
    bot._response_runner.inbox.drain_inbox_responses = AsyncMock(return_value=responses_drained)
    bot._response_runner.inbox._incomplete_inbox_responses_recoverable = response_recovery_complete


def install_send_response_mock(bot: RuntimeBot, send_response: AsyncMock) -> None:
    """Route visible delivery through one target-explicit send-response mock."""
    wrap_extracted_collaborators(bot, "_delivery_gateway")

    async def _send_text(request: SendTextRequest) -> str | None:
        return await send_response(
            target=request.target,
            response_text=request.response_text,
            skip_mentions=request.skip_mentions,
            tool_trace=request.tool_trace,
            extra_content=request.extra_content,
        )

    bot._delivery_gateway.send_text = AsyncMock(side_effect=_send_text)
    # A steward's hidden route is no response; tests read its content from this mock.
    bot._delivery_gateway.send_route = AsyncMock(return_value="$route")

    async def _deliver_final(request: FinalDeliveryRequest) -> FinalDeliveryOutcome:
        event_id = await send_response(
            target=request.target,
            response_text=request.response_text,
            skip_mentions=False,
            tool_trace=request.tool_trace,
            extra_content=request.extra_content,
        )
        delivery_kind = "edited" if request.existing_event_id is not None else "sent"
        if event_id is None:
            if request.existing_event_id is not None:
                return _outcome(
                    Failed(FailureCause.DELIVERY_FAILED),
                    event_id=request.existing_event_id,
                    is_visible_response=True,
                    final_visible_body=request.response_text,
                    extra_content=request.extra_content,
                )
            return _outcome(Failed(FailureCause.DELIVERY_FAILED))
        return _outcome(
            Completed(),
            event_id=event_id,
            is_visible_response=True,
            final_visible_body=request.response_text,
            delivery_kind=delivery_kind,
            extra_content=request.extra_content,
        )

    bot._delivery_gateway.deliver_final = AsyncMock(side_effect=_deliver_final)
    replace_turn_deps(bot, delivery_gateway=bot._delivery_gateway)
    replace_response_runner_deps(bot, delivery_gateway=bot._delivery_gateway)


async def record_turn_answered(bot: RuntimeBot, request: ResponseRequest) -> None:
    """Settle a faked response's sources and record its turn answered, as a real reply's records do."""
    await bot._journal_dispatcher.store.settle_many(request.sources.pending_event_ids)
    turn_store = unwrap_extracted_collaborator(bot._turn_store)
    await turn_store.deps.turn_records.write(turn_rows.complete_turn_of, request.sources.logical_source_event_ids)


def install_generate_response_mock(bot: RuntimeBot, generate_response: AsyncMock) -> None:
    """Route response execution through one envelope-explicit generate-response mock."""
    wrap_extracted_collaborators(bot, "_response_runner")

    def _resolved_event_id_from_test_result(
        result: FinalDeliveryOutcome | str | None,
    ) -> str | None:
        if isinstance(result, FinalDeliveryOutcome):
            return result.final_visible_event_id
        return result

    async def _generate(request: ResponseRequest) -> SourceFate:
        if request.payload_preparation is not None:
            try:
                request = await bot._request_payload_preparer.prepare(request)
            except Exception:
                # A real reply's records would show the failure and settle its sources.
                return Owned()
        attachment_ids = list(request.attachment_ids) if request.attachment_ids is not None else None
        result = await generate_response(
            prompt=request.prompt,
            thread_history=request.thread_history,
            existing_event_id=request.existing_event_id,
            user_id=request.user_id,
            media=request.media,
            attachment_ids=attachment_ids,
            model_prompt=request.model_prompt,
            transient_enrichment_items=request.transient_enrichment_items,
            system_enrichment_items=request.system_enrichment_items,
            response_envelope=request.response_envelope,
            correlation_id=request.correlation_id,
            matrix_run_metadata=request.matrix_run_metadata,
        )
        if isinstance(result, Owned | Unclaimed):
            # The mock says what its response did with the sources.
            return result
        event_id = _resolved_event_id_from_test_result(result)
        if event_id is not None:
            await record_turn_answered(bot, request)
        # A faked answer's sources are settled above; a faked silence leaves them pending, as a released reply does.
        return Owned()

    bot._response_runner.generate_response = AsyncMock(side_effect=_generate)
    replace_turn_deps(bot, response_runner=bot._response_runner)


def install_edit_message_mock(bot: RuntimeBot, edit_message: AsyncMock) -> None:
    """Route Matrix edits through one argument-expanded edit-message mock."""
    wrap_extracted_collaborators(bot, "_delivery_gateway")

    async def _edit_text(request: EditTextRequest) -> bool:
        return await edit_message(
            request.target.room_id,
            request.event_id,
            request.new_text,
            request.target.resolved_thread_id,
            tool_trace=request.tool_trace,
            extra_content=request.extra_content,
        )

    bot._delivery_gateway.edit_text = AsyncMock(side_effect=_edit_text)
    replace_turn_deps(bot, delivery_gateway=bot._delivery_gateway)
    replace_response_runner_deps(bot, delivery_gateway=bot._delivery_gateway)


def install_model_providers(monkeypatch: pytest.MonkeyPatch, providers: Mapping[str, "ModelProvider"]) -> None:
    """Build the models ``providers`` names as the providers it maps them to, and every other model as before.

    An earlier install builds the other models; a model no install maps raises ``LookupError`` instead of building
    a real provider. ``providers`` is read at every build, so a test may replace a provider between two turns.
    """
    earlier = provider_registry.build_model_provider

    def build(
        config: Config,
        paths: RuntimePaths,
        model_name: str = "default",
        *,
        purpose: AIPurpose = "chat",
        execution_identity: "ToolExecutionIdentity | None" = None,
    ) -> "ModelProvider":
        if model_name in providers:
            return providers[model_name]
        if earlier is _REAL_BUILD_MODEL_PROVIDER:
            msg = f"no provider installed for model {model_name!r}"
            raise LookupError(msg)
        return earlier(config, paths, model_name, execution_identity=execution_identity, purpose=purpose)

    monkeypatch.setattr(provider_registry, "build_model_provider", build)

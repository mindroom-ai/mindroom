"""Shared post-response effects for Matrix delivery flows."""

from __future__ import annotations

from contextvars import Context
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom import interactive
from mindroom.background_tasks import create_background_task
from mindroom.final_delivery import FinalDeliveryOutcome, Owed
from mindroom.interactive_models import InteractivePrompt
from mindroom.matrix.conversation_reads import DeliveredResponse
from mindroom.runtime_protocols import SupportsClientConfigMemberships  # noqa: TC001
from mindroom.thread_summary import schedule
from mindroom.thread_summary.automatic import maybe_generate_thread_summary
from mindroom.thread_summary.schedule import should_queue_thread_summary as should_queue_thread_summary_check
from mindroom.timing import timed
from mindroom.tool_system.events import strip_visible_tool_markers

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import nio
    import structlog

    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.matrix.conversation_reads import ConversationReader
    from mindroom.message_target import MessageTarget

__all__ = ["PostResponseEffectsDeps", "PostResponseEffectsSupport", "ResponseOutcome", "apply_post_response_effects"]


@dataclass(frozen=True)
class ResponseOutcome:
    """Terminal response facts needed for post-delivery side effects.

    ``response_target`` names the conversation the response went to: its session, and the thread a thread summary
    is queued for.
    """

    response_run_id: str | None = None
    run_succeeded: bool = True
    response_target: MessageTarget | None = None
    thread_summary_message_count_hint: int | None = None
    thread_summary_entity_name: str | None = None
    turn_disallows_tools: bool = False
    protected_reply: bool = False

    @property
    def session_id(self) -> str | None:
        """Return the session of the conversation the response went to."""
        return self.response_target.session_id if self.response_target is not None else None


@dataclass(frozen=True)
class PostResponseEffectsDeps:
    """Narrow side-effect surface needed to finalize one response."""

    logger: structlog.stdlib.BoundLogger
    add_interactive_buttons: Callable[[str, interactive.InteractiveMetadata], Awaitable[None]] | None = None
    queue_memory_persistence: Callable[[], None] | None = None
    queue_skill_review: Callable[[str], Awaitable[None]] | None = None
    # Receives the reply's cost (zero for no priced model, None if unknown) and whether it succeeded.
    notify_response_finished: Callable[[float | None, bool], None] | None = None
    persist_response_event_id: Callable[[str, str], Awaitable[None]] | None = None
    should_queue_thread_summary: Callable[[str, str, int | None], bool] | None = None
    queue_thread_summary: Callable[[str, str, str | None, DeliveredResponse], None] | None = None


@dataclass(frozen=True)
class PostResponseEffectsSupport:
    """Shared support used to build per-response post-effect deps."""

    runtime: SupportsClientConfigMemberships
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    conversation_reader: ConversationReader
    membership: PrincipalStore
    agent_name: str

    def _client(self) -> nio.AsyncClient:
        """Return the current Matrix client for interactive follow-up effects."""
        client = self.runtime.client
        if client is None:
            msg = "Matrix client is not ready for post-response effects"
            raise RuntimeError(msg)
        return client

    def _should_queue_thread_summary(
        self,
        room_id: str,
        thread_id: str,
        message_count_hint: int | None,
    ) -> bool:
        """Return whether a thread-summary check should be queued for this response."""
        return should_queue_thread_summary_check(
            room_id=room_id,
            thread_id=thread_id,
            config=self.runtime.config,
            runtime_paths=self.runtime_paths,
            message_count_hint=message_count_hint,
        )

    @timed("maybe_generate_thread_summary")
    async def _timed_thread_summary(
        self,
        *,
        summary_coro: Awaitable[None],
    ) -> None:
        """Run thread-summary generation with duration logging."""
        await summary_coro

    def _queue_thread_summary(
        self,
        room_id: str,
        thread_id: str,
        entity_name: str | None,
        delivered_response: DeliveredResponse,
        *,
        retitle: bool = False,
        use_global_ai_policy: bool | None = None,
    ) -> None:
        """Queue background thread summarization with timing instrumentation; ``retitle`` summarizes whatever the count."""
        summary_coro = maybe_generate_thread_summary(
            client=self._client(),
            room_id=room_id,
            thread_id=thread_id,
            config=self.runtime.config,
            runtime_paths=self.runtime_paths,
            conversation_reader=self.conversation_reader,
            delivered_response=delivered_response,
            entity_name=entity_name or self.agent_name,
            membership_index=self.runtime.agent_reply_memberships,
            retitle=retitle,
            use_global_ai_policy=use_global_ai_policy,
        )
        create_background_task(
            self._timed_thread_summary(
                summary_coro=summary_coro,
            ),
            name=f"thread_summary_{room_id}_{thread_id}",
            owner=self.runtime,
            # Call writebacks are never a continuation of the caller's ambient AI policy scope.
            context=Context() if retitle else None,
        )

    def retitle_thread(
        self,
        room_id: str,
        thread_id: str,
        *,
        event_id: str,
        body: str,
        use_global_ai_policy: bool = True,
    ) -> None:
        """Queue a summary of the thread now, whatever its count, counting the message this bot just posted there."""
        self._queue_thread_summary(
            room_id,
            thread_id,
            None,
            DeliveredResponse(event_id=event_id, body=body),
            retitle=True,
            use_global_ai_policy=use_global_ai_policy,
        )

    def build_deps(
        self,
        *,
        room_id: str,
        membership_turn_id: str,
        queue_memory_persistence: Callable[[], None] | None = None,
        queue_skill_review: Callable[[str], Awaitable[None]] | None = None,
        notify_response_finished: Callable[[float | None, bool], None] | None = None,
        persist_response_event_id: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> PostResponseEffectsDeps:
        """Build the per-response post-effect dependency surface."""

        async def add_interactive_buttons(
            event_id: str,
            interactive_metadata: interactive.InteractiveMetadata,
        ) -> None:
            expected = InteractivePrompt(
                creator_agent=self.agent_name,
                question_text=interactive_metadata.question_text,
                options=interactive_metadata.option_map,
                option_labels=interactive_metadata.option_labels,
                source_event_id=membership_turn_id,
            )
            if not await self.membership.interactive_prompt_is_current(
                room_id=room_id,
                question_event_id=event_id,
                expected=expected,
            ):
                return
            await interactive.add_reaction_buttons(
                self._client(),
                room_id,
                event_id,
                interactive_metadata.options_as_list(),
            )

        return PostResponseEffectsDeps(
            logger=self.logger,
            add_interactive_buttons=add_interactive_buttons,
            queue_memory_persistence=queue_memory_persistence,
            queue_skill_review=queue_skill_review,
            notify_response_finished=notify_response_finished,
            persist_response_event_id=persist_response_event_id,
            should_queue_thread_summary=self._should_queue_thread_summary,
            queue_thread_summary=self._queue_thread_summary,
        )


def _notify_response_finished(
    final_delivery_outcome: FinalDeliveryOutcome,
    outcome: ResponseOutcome,
    deps: PostResponseEffectsDeps,
) -> None:
    """Tell automations a response is final, successful or not, so one waiting on it can verify its files.

    Budgets learn what the reply cost from the same notice.
    """
    if deps.notify_response_finished is None:
        return
    try:
        # A protected run can complete even if its answer is withheld. An owed answer also finished generation.
        succeeded = outcome.run_succeeded and (
            outcome.protected_reply
            or final_delivery_outcome.completed
            or isinstance(final_delivery_outcome.ending, Owed)
        )
        deps.notify_response_finished(final_delivery_outcome.response_cost_usd, succeeded)
    except Exception:
        deps.logger.exception("Failed to notify automations of a finished response", session_id=outcome.session_id)


def _delivered_body(final_delivery_outcome: FinalDeliveryOutcome) -> str:
    """Return the delivered text; only a reply with a tool trace has display markers to drop."""
    body = final_delivery_outcome.final_visible_body or ""
    return strip_visible_tool_markers(body) if final_delivery_outcome.tool_trace else body


def _mark_delivered_thread(
    final_delivery_outcome: FinalDeliveryOutcome,
    outcome: ResponseOutcome,
) -> tuple[str, str] | None:
    """Return the room and thread a completed answer was delivered to, marking its prompt-only title stale."""
    target = outcome.response_target
    if (
        not outcome.run_succeeded
        or not final_delivery_outcome.completed
        or final_delivery_outcome.final_visible_event_id is None
        or target is None
        or target.resolved_thread_id is None
    ):
        return None
    schedule.THREAD_SUMMARY_BASELINES.supersede_provisional_title(target.room_id, target.resolved_thread_id)
    return target.room_id, target.resolved_thread_id


async def _link_response_event(
    response_event_id: str | None,
    outcome: ResponseOutcome,
    deps: PostResponseEffectsDeps,
) -> None:
    """Link the response event to its run for replies that do not link during outbox settlement."""
    if (
        outcome.response_run_id is not None
        and response_event_id is not None
        and deps.persist_response_event_id is not None
    ):
        try:
            await deps.persist_response_event_id(outcome.response_run_id, response_event_id)
        except Exception:
            deps.logger.exception(
                "Failed to persist response event linkage in run metadata",
                session_id=outcome.session_id,
                run_id=outcome.response_run_id,
                response_event_id=response_event_id,
            )


def _queue_memory(outcome: ResponseOutcome, deps: PostResponseEffectsDeps) -> None:
    """Save conversation memory for a completed run, independently of its Matrix delivery."""
    if outcome.run_succeeded and deps.queue_memory_persistence is not None:
        try:
            deps.queue_memory_persistence()
        except Exception:
            deps.logger.exception(
                "Failed to queue memory persistence after response",
                session_id=outcome.session_id,
                room_id=outcome.response_target.room_id if outcome.response_target is not None else None,
                thread_id=(outcome.response_target.resolved_thread_id if outcome.response_target is not None else None),
            )


async def apply_post_response_effects(
    final_delivery_outcome: FinalDeliveryOutcome,
    outcome: ResponseOutcome,
    deps: PostResponseEffectsDeps,
) -> None:
    """Apply the shared side effects that happen after response delivery is known."""
    response_event_id = final_delivery_outcome.final_visible_event_id
    # Before any await, so a prompt title still generating sees the answer is out.
    delivered_thread = _mark_delivered_thread(final_delivery_outcome, outcome)
    _notify_response_finished(final_delivery_outcome, outcome, deps)
    # FINAL is the only publication for a protected reply. Skill learning can publish file diffs too.
    if outcome.protected_reply:
        _queue_memory(outcome, deps)
        return

    if (
        response_event_id is not None
        and deps.add_interactive_buttons is not None
        and final_delivery_outcome.completed
        and final_delivery_outcome.final_visible_body is not None
        and final_delivery_outcome.interactive_metadata is not None
    ):
        await deps.add_interactive_buttons(
            response_event_id,
            final_delivery_outcome.interactive_metadata,
        )
    elif response_event_id is not None and (
        "React with an emoji or type the number to respond." in (final_delivery_outcome.final_visible_body or "")
        or final_delivery_outcome.interactive_metadata is not None
    ):
        deps.logger.warning(
            "Interactive question buttons skipped",
            response_event_id=response_event_id,
            add_interactive_buttons_is_none=deps.add_interactive_buttons is None,
            ending=type(final_delivery_outcome.ending).__name__,
            final_visible_body_is_none=final_delivery_outcome.final_visible_body is None,
            interactive_metadata_is_none=final_delivery_outcome.interactive_metadata is None,
        )

    await _link_response_event(response_event_id, outcome, deps)
    _queue_memory(outcome, deps)

    if outcome.run_succeeded and deps.queue_skill_review is not None and outcome.response_run_id is not None:
        try:
            await deps.queue_skill_review(outcome.response_run_id)
        except Exception:
            deps.logger.exception(
                "Failed to queue skill review after response",
                session_id=outcome.session_id,
                run_id=outcome.response_run_id,
            )

    if (
        not outcome.turn_disallows_tools
        and delivered_thread is not None
        and response_event_id is not None
        and (
            deps.should_queue_thread_summary is None
            or deps.should_queue_thread_summary(*delivered_thread, outcome.thread_summary_message_count_hint)
        )
        and deps.queue_thread_summary is not None
    ):
        deps.queue_thread_summary(
            *delivered_thread,
            outcome.thread_summary_entity_name,
            # Nothing has echoed this event back yet, so the projection the
            # summary reads stops one message before the answer it is being
            # queued for. The gate just above already counted that answer;
            # handing the fact over is what makes the pass agree with it.
            DeliveredResponse(
                event_id=response_event_id,
                body=_delivered_body(final_delivery_outcome),
            ),
        )

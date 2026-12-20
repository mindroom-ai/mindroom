"""Offer new, proven human turns at the locked response seam."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from mindroom.agent_loop.helper import complete_prompt_with_failed_usage
from mindroom.ai_policy import entity_ai_policy_scope, is_model_allowed
from mindroom.constants import MID_TURN_MODE_KEY
from mindroom.dispatch_recovery_context import live_turn_source
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.helper_usage import record_budgeted_system_usage
from mindroom.hooks.authored_types import AuthoredReply, AuthoredTurn, IsolatedCompletionError
from mindroom.hooks.context import AuthoredTurnContext
from mindroom.hooks.execution import emit_authored_turn
from mindroom.hooks.types import EVENT_TURN_AUTHORED
from mindroom.matrix.agent_authored import carries_agent_authored_marker
from mindroom.matrix.client_visible_messages import latest_visible_sources
from mindroom.matrix.room_membership import capture_room_dispatch_evidence
from mindroom.matrix.visible_body import strip_matrix_rich_reply_fallback
from mindroom.matrix_identifiers import validate_matrix_user_id
from mindroom.mid_turn import MidTurnMode
from mindroom.providers.isolated import IsolatedHttpClient, isolated_model_logging
from mindroom.providers.registry import build_isolated_model_provider, isolated_route
from mindroom.reply_lifecycle import SpanKind
from mindroom.reply_scope import current_span
from mindroom.reply_turn.request import correlation_id_for_request
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.turn_model import ModelScope, TurnBudget, resolve_turn_model
from mindroom.turn_origin import TurnIntent

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.config.main import Config
    from mindroom.hooks.context import HookContextSupport
    from mindroom.hooks.registry import HookRegistry
    from mindroom.llm.usage import HelperUsage
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.participation import ParticipationGate
    from mindroom.providers.isolated import IsolatedModelRoute
    from mindroom.reply_turn.locked_turn import LockedTurns
    from mindroom.reply_turn.request import ResponseRequest

_MAX_SOURCE_AGE_SECONDS = 900
_TEXT_FIELDS = frozenset(
    {"body", "msgtype", "format", "formatted_body", "m.mentions", "m.relates_to", MID_TURN_MODE_KEY},
)

__all__ = ["AuthoredAdmission", "authored_offer_registry", "offer_authored_turn"]


@dataclass(frozen=True, slots=True)
class AuthoredAdmission:
    """An optional public reply and the ephemeral proof the final response hook may carry."""

    turn: AuthoredTurn
    reply: AuthoredReply | None
    config: Config


def _origin(request: ResponseRequest) -> tuple[str, str] | None:
    """Select the physical human source, never a relay's content, command, or delegated requester."""
    source = request.response_envelope
    origin = source.origin
    if (
        origin.acts_for_requester
        or origin.effective_automation_origin is not None
        or origin.restrictions.is_restricted
        or not (
            request.sources.pending_event_ids == request.sources.logical_source_event_ids == (source.source_event_id,)
        )
    ):
        return None
    if (
        origin._human_authored
        and origin.source_kind == MESSAGE_SOURCE_KIND
        and origin.intent is TurnIntent.USER_MESSAGE
    ):
        return source.source_event_id, origin.transport_sender_id
    preparation = request.payload_preparation
    route = request.prompt_source_event_ids
    if (
        origin.intent is TurnIntent.ROUTER_HANDOFF
        and preparation is not None
        and preparation.authored_route_sender is not None
        and len(route) == 1
        and preparation.routed_revision in (None, [0, route[0]])
        and route[0] in request.sources.discovery_event_ids
    ):
        return route[0], preparation.authored_route_sender
    return None


def _authored_text(source: ResolvedVisibleMessage, author: str) -> str | None:
    content = source.content
    mode = content.get(MID_TURN_MODE_KEY, MidTurnMode.AUTO)
    if (
        source.sender != author
        or source.event_type != "m.room.message"
        or content.get("msgtype") != "m.text"
        or source.latest_event_id != source.event_id
        or source.edited_timestamp is not None
        or not source.original_content_known
        or not source.original_timestamp_known
        or carries_agent_authored_marker(content)
        or content.keys() - _TEXT_FIELDS
        or not isinstance(mode, str)
        or mode not in MidTurnMode
    ):
        return None
    relation = content.get("m.relates_to")
    if relation is not None and (not isinstance(relation, dict) or relation.get("rel_type") not in (None, "m.thread")):
        return None
    text = content.get("body")
    if not isinstance(text, str):
        return None
    # Do not allow a quoted fallback to supply new authority, even when the client omitted its relation.
    text = strip_matrix_rich_reply_fallback(text)
    return text if text.strip() and not text.startswith("> ") else None


def _structured_mentions(source: ResolvedVisibleMessage) -> tuple[str, ...] | None:
    """Read exact individual addressees, with no inference from the text or display names."""
    mentions = source.content.get("m.mentions")
    if not isinstance(mentions, dict) or mentions.get("room", False) is not False:
        return None
    user_ids = mentions.get("user_ids")
    if not isinstance(user_ids, list) or not user_ids:
        return None
    exact: dict[str, None] = {}
    try:
        for user_id in user_ids:
            if not isinstance(user_id, str) or user_id in exact:
                return None
            validate_matrix_user_id(user_id)
            exact[user_id] = None
    except ValueError:
        return None
    return tuple(exact)


def authored_offer_registry(
    locked: LockedTurns,
    request: ResponseRequest,
    *,
    source_request: ResponseRequest | None = None,
) -> HookRegistry | None:
    """Snapshot authored eligibility before any eager placeholder or ordinary preparation."""
    source = source_request or request
    registry = locked.deps.tool_runtime.hook_context.registry
    span = current_span()
    if (
        not registry.has_hooks(EVENT_TURN_AUTHORED)
        or span is None
        or span.span.kind is not SpanKind.TURN
        or live_turn_source() != (source.room_id, source.response_envelope.source_event_id)
        or request.contact is not None
        or request.disposition is not None
        or request.edit_regeneration
        or request.existing_event_id is not None
        or request.rerun_of_event_id is not None
        or request.interactive_span_id is not None
        or request.has_media
    ):
        return None
    return registry


@dataclass(frozen=True, slots=True)
class _Access:
    request: ResponseRequest
    hooks: HookContextSupport
    runtime: BotRuntimeView
    model_scope: ModelScope
    budget: TurnBudget
    model_name: str
    source_current: Callable[[], Awaitable[bool]]

    def route(self) -> IsolatedModelRoute | None:
        live = self.runtime.config
        if self.model_scope.entity not in live.agents:
            return None
        if (
            resolve_turn_model(live, self.hooks.runtime_paths, self.model_scope, self.budget).model_name
            != self.model_name
        ):
            return None
        return isolated_route(live, self.hooks.runtime_paths, self.model_name)

    async def complete(
        self,
        route: IsolatedModelRoute,
        prompt: str,
        instructions: Sequence[str],
        authorize: Callable[[], Awaitable[Callable[[], bool] | None]],
    ) -> str:
        """Run the configured chat policy and retain only metadata, including for failed or cancelled calls."""
        usage: list[HelperUsage] = []
        paths = self.hooks.runtime_paths
        runtime = self.runtime
        config, registry = runtime.config, self.hooks.registry
        started_at = datetime.now(UTC)

        async def prepare_dispatch() -> Callable[[], bool] | None:
            # Capture before the plugin proof so ingestion during either awaited proof can veto the body.
            client = runtime.client
            if (
                client is None
                or (room_evidence := capture_room_dispatch_evidence(client, self.request.room_id)) is None
            ):
                return None
            still_authorized = await authorize()
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError
            # A plugin's live room lookup can outlast the source and requester proof from preflight.
            if still_authorized is None or not await self.source_current():
                return None

            def validate() -> bool:
                live = runtime.config
                with entity_ai_policy_scope(live, self.hooks.agent_name):
                    return (
                        live is config
                        and self.hooks.registry is registry
                        and runtime.accepting_work
                        and self.route() == route
                        and is_model_allowed(
                            live.ai_policy,
                            live.models,
                            route.model_name,
                            purpose="chat",
                        )
                        and still_authorized() is True
                        and runtime.client is client
                        and room_evidence()
                    )

            return validate

        try:
            if self.route() == route and await self.source_current():
                with isolated_model_logging():
                    async with IsolatedHttpClient(route, prepare_dispatch) as client:
                        provider = await asyncio.to_thread(build_isolated_model_provider, config, paths, route, client)
                        result = await complete_prompt_with_failed_usage(
                            provider,
                            prompt,
                            instructions=instructions,
                            on_failed_usage=usage.append,
                        )
                        usage.append(result.usage)
                if result.stop_reason in (None, "end", "output_limit") and await self.source_current():
                    return result.content
        except Exception:  # noqa: S110 - do not log or retain a provider exception
            # The SDK can retain headers, response bodies, and request frames on the original exception.
            pass
        finally:
            for entry in usage:
                await record_budgeted_system_usage(
                    entry,
                    config=config,
                    runtime_paths=paths,
                    kind="authored_completion",
                    requester_id=self.request.user_id,
                    monitor=self.budget.monitor,
                    started_at=started_at,
                )
        msg = "Isolated completion refused or unavailable."
        raise IsolatedCompletionError(msg)


async def _read_unedited_source(locked: LockedTurns, room_id: str, event_id: str) -> ResolvedVisibleMessage | None:
    """Verify the visible original against the live replacement relations, not a cached transcript."""
    async with asyncio.timeout(10):
        sources = await latest_visible_sources(locked.deps.runtime.client, room_id, (event_id,), ())
        source = sources.get(event_id)
        if source is None or source.latest_event_id != event_id:
            return None
        hydrator = locked.deps.resolver.deps.conversation_reader.hydrator
        if not await hydrator.source_is_unedited(room_id, source):
            return None
        # A redaction can commit locally while the replacement relations request is in flight.
        deleted = await locked.deps.replies.store.deleted_event_ids(room_id, (event_id,))
        return None if deleted else source


async def offer_authored_turn(
    locked: LockedTurns,
    source_request: ResponseRequest,
    request: ResponseRequest,
    *,
    registry: HookRegistry,
    model_scope: ModelScope,
    budget: TurnBudget,
    participation: ParticipationGate | None,
) -> AuthoredAdmission | None:
    """Prove one fresh source and invoke only the hooks that can run for this admitted agent."""
    hooks = locked.deps.tool_runtime.hook_context
    if (
        authored_offer_registry(locked, request, source_request=source_request) is not registry
        or (participation is not None and not participation.approved)
        or (proof := _origin(source_request)) is None
    ):
        return None
    event_id, author = proof
    runtime = locked.deps.runtime
    config = runtime.config
    target = request.response_envelope.target

    async def read_source() -> ResolvedVisibleMessage | None:
        if (
            hooks.registry is not registry
            or runtime.config is not config
            or not runtime.accepting_work
            or not await locked.request_remains_authorized(request)
            or canonical_human_requester_id(author, runtime.config, hooks.runtime_paths) != request.user_id
        ):
            return None
        return await _read_unedited_source(locked, request.room_id, event_id)

    try:
        source = await read_source()
    except Exception:
        # An unavailable optional proof must not postpone an otherwise admissible ordinary response.
        return None
    if source is None or not (text := _authored_text(source, author)):
        return None
    if (
        type(source.timestamp) is not int
        or source.timestamp < runtime.runtime_started_at * 1000
        or abs(time.time() - source.timestamp / 1000) > _MAX_SOURCE_AGE_SECONDS
        or any(entry.event_id == event_id and entry.latest_event_id != event_id for entry in request.thread_history)
    ):
        return None

    mention_user_ids = _structured_mentions(source)

    async def current() -> bool:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            return False
        try:
            live = await read_source()
            return (
                live is not None
                and live.timestamp == source.timestamp
                and _authored_text(live, author) == text
                and _structured_mentions(live) == mention_user_ids
                and hooks.registry is registry
                and runtime.config is config
                and runtime.accepting_work
                and await locked.request_remains_authorized(request)
            )
        except Exception:
            # Optional proof must not turn a transient membership or event-read failure into an answer.
            return False

    model_name = resolve_turn_model(runtime.config, hooks.runtime_paths, model_scope, budget).model_name
    access = _Access(request, hooks, runtime, model_scope, budget, model_name, current)
    turn = AuthoredTurn(
        turn_id=request.turn_id,
        author_id=author,
        source_event_id=event_id,
        server_timestamp_ms=source.timestamp,
        revision=(0, event_id),
        text=text,
        agent_name=hooks.agent_name,
        agent_user_id=locked.deps.matrix_full_id,
        model_name=model_name,
        room_id=target.room_id,
        thread_id=target.resolved_thread_id,
        mention_user_ids=mention_user_ids,
        _check=current,
        _route=access.route,
        _complete=access.complete,
    )
    context = AuthoredTurnContext(
        **hooks.base_kwargs(EVENT_TURN_AUTHORED, correlation_id_for_request(request)),
        turn=turn,
        turn_id=turn.turn_id,
    )
    offered, reply = await emit_authored_turn(registry, context)
    return AuthoredAdmission(turn, reply, config) if offered else None

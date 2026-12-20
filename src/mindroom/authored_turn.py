"""Offer new, proven human turns at the locked response seam."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from html import unescape
from typing import TYPE_CHECKING
from urllib.parse import quote

from mindroom.agent_loop.helper import complete_prompt_with_failed_usage
from mindroom.ai_policy import entity_ai_policy_scope, is_model_allowed
from mindroom.authorization import sender_has_explicit_reply_access
from mindroom.constants import MID_TURN_MODE_KEY
from mindroom.dispatch_recovery_context import live_turn_source
from mindroom.dispatch_source import MESSAGE_SOURCE_KIND
from mindroom.helper_usage import record_budgeted_system_usage
from mindroom.hooks.authored_types import AuthoredReply, AuthoredTurn, IsolatedCompletionError
from mindroom.hooks.context import AuthoredTurnContext
from mindroom.hooks.execution import emit_authored_turn, hook_targets
from mindroom.hooks.types import EVENT_TURN_AUTHORED
from mindroom.matrix.agent_authored import carries_agent_authored_marker
from mindroom.matrix.client_visible_messages import latest_visible_sources
from mindroom.matrix.room_membership import capture_room_dispatch_evidence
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


def _origin(request: ResponseRequest, requester_id: str) -> tuple[str, str | None] | None:
    """Select the original event and, for direct ingress, its independently known sender."""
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
        and preparation.authored_route_sender == requester_id
        and len(route) == 1
        and preparation.routed_revision in (None, [0, route[0]])
        and route[0] in request.sources.discovery_event_ids
    ):
        # The steward attests to the requester, not the original event's physical sender.
        return route[0], None
    return None


def _plain_rich_line(html: str, responder_id: str | None) -> str | None:
    """Project only lossless inline tags and the stock leading, exact user pill."""
    if responder_id is not None:
        href = "https://matrix.to/#/" + quote(responder_id, safe="@:$&+,;=-_.!~*'()")
        if (pill := re.match(r'<a href="([^"<>]+)">(@[^<>]+)</a>', html)) and unescape(pill[1]) == href:
            label = unescape(pill[2])
            tail = html[pill.end() :]
            if re.match(r"(?: |\u00a0|&nbsp;|&#160;|&#x[aA]0;)", tail) and not any(
                char in label for char in "\r\n\u00a0"
            ):
                return label + projected if (projected := _plain_rich_line(tail, None)) is not None else None
    tags = {"strong", "b", "em", "i", "u"}
    stack: list[str] = []
    parts: list[str] = []
    for token in re.split(r"(<[^<>]*>)", re.sub(r"(<br ?/?>)\n", r"\1", html)):
        if token in {"<br>", "<br/>", "<br />"}:
            parts.append("\n")
        elif stack and token == f"</{stack[-1]}>":
            stack.pop()
        elif token.startswith("<") and token.endswith(">") and token[1:-1] in tags:
            stack.append(token[1:-1])
        elif "<" in token:
            return None
        else:
            literal = unescape(token)
            if re.search(r"[\r\n\t\f]", literal):
                return None
            parts.append(literal)
    return None if stack else "".join(parts)


def _rich_matches_plain(html: str, text: str, responder_id: str | None) -> bool:
    paragraphs = html.removesuffix("\n")
    blocks = (
        re.split(r"</p>\n?<p>", paragraphs[3:-4])
        if paragraphs.startswith("<p>") and paragraphs.endswith("</p>")
        else [html]
    )
    lines = [_plain_rich_line(block, responder_id if index == 0 else None) for index, block in enumerate(blocks)]
    # Raw runs of spaces and line-edge spaces are collapsed by HTML, unlike a non-breaking space.
    return (
        all(line is not None for line in lines)
        and "\n\n".join(line or "" for line in lines) == text
        and re.search(r"(^|\n) | {2,}| (\n|$)", text) is None
    )


def _authored_source(
    source: ResolvedVisibleMessage,
    author: str,
    responder_id: str,
) -> tuple[str, tuple[str, ...] | None] | None:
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
    if not isinstance(text, str) or not text.strip() or text.lstrip().startswith(">"):
        return None
    mentions = _structured_mentions(source)
    if "format" in content or "formatted_body" in content:
        html = content.get("formatted_body")
        mentioned = responder_id if mentions == (responder_id,) else None
        if content.get("format") != "org.matrix.custom.html" or not isinstance(html, str):
            return None
        if not _rich_matches_plain(html, text, mentioned):
            return None
    return text, mentions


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
    hooks = locked.deps.tool_runtime.hook_context
    registry = hooks.registry
    span = current_span()
    if (
        not any(
            hook_targets(hook, hooks.agent_name, (request.room_id,)) for hook in registry.hooks_for(EVENT_TURN_AUTHORED)
        )
        or span is None
        or span.span.kind is not SpanKind.TURN
        or live_turn_source() != (source.room_id, source.response_envelope.source_event_id)
        or request.contact is not None
        or request.requires_model_loop
        or request.disposition is not None
        or request.edit_regeneration
        or request.existing_event_id is not None
        or request.rerun_of_event_id is not None
        or request.interactive_span_id is not None
        or request.has_media
        or not sender_has_explicit_reply_access(
            request.response_envelope.requester_id,
            hooks.agent_name,
            locked.deps.runtime.config,
            hooks.runtime_paths,
        )
    ):
        return None
    return registry


@dataclass(frozen=True, slots=True)
class _Access:
    requester_id: str | None
    hooks: HookContextSupport
    runtime: BotRuntimeView
    model_scope: ModelScope
    budget: TurnBudget
    model_name: str
    source_current: Callable[[], Awaitable[bool]]
    authority: Callable[[], bool]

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
        config = runtime.config
        started_at = datetime.now(UTC)

        async def prepare_dispatch() -> Callable[[], bool] | None:
            if not self.authority():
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
                        self.route() == route
                        and is_model_allowed(
                            live.ai_policy,
                            live.models,
                            route.model_name,
                            purpose="chat",
                        )
                        and still_authorized() is True
                        and self.authority()
                    )

            return validate

        try:
            if self.route() == route and await self.source_current():
                with isolated_model_logging():
                    async with IsolatedHttpClient(route, prepare_dispatch) as client:
                        provider = await asyncio.to_thread(build_isolated_model_provider, config, paths, client)
                        result = await complete_prompt_with_failed_usage(
                            provider,
                            prompt,
                            instructions=instructions,
                            on_failed_usage=usage.append,
                        )
                        usage.append(result.usage)
                if result.stop_reason == "end" and await self.source_current():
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
                    requester_id=self.requester_id,
                    monitor=self.budget.monitor,
                    started_at=started_at,
                )
        msg = "Isolated completion refused or unavailable."
        raise IsolatedCompletionError(msg)


async def _read_unedited_source(locked: LockedTurns, room_id: str, event_id: str) -> ResolvedVisibleMessage | None:
    """Verify the visible original against the live replacement relations, not a cached transcript."""
    async with asyncio.timeout(10):
        sources = await latest_visible_sources(
            locked.deps.runtime.client,
            room_id,
            (event_id,),
            (),
            inline_text_only=True,
        )
        source = sources.get(event_id)
        if source is None or source.latest_event_id != event_id:
            return None
        hydrator = locked.deps.resolver.deps.conversation_reader.hydrator
        if not await hydrator.source_is_unedited(room_id, source):
            return None
        # A redaction can commit locally while the replacement relations request is in flight.
        deleted = await locked.deps.replies.store.deleted_event_ids(room_id, (event_id,))
        return None if deleted else source


def _fresh_original(source: ResolvedVisibleMessage, request: ResponseRequest, runtime: BotRuntimeView) -> bool:
    return (
        type(source.timestamp) is int
        and source.timestamp >= runtime.runtime_started_at * 1000
        and abs(time.time() - source.timestamp / 1000) <= _MAX_SOURCE_AGE_SECONDS
        and not any(
            entry.event_id == source.event_id and entry.latest_event_id != source.event_id
            for entry in request.thread_history
        )
    )


async def offer_authored_turn(
    locked: LockedTurns,
    source_request: ResponseRequest,
    request: ResponseRequest,
    *,
    registry: HookRegistry,
    model_scope: ModelScope,
    budget: TurnBudget,
    participation: ParticipationGate | None,
    span_id: str,
) -> AuthoredAdmission | None:
    """Prove one fresh source and invoke only the hooks that can run for this admitted agent."""
    hooks = locked.deps.tool_runtime.hook_context
    if (
        (requester_id := request.user_id) is None
        or authored_offer_registry(locked, request, source_request=source_request) is not registry
        or (participation is not None and not participation.approved)
        or (proof := _origin(source_request, requester_id)) is None
    ):
        return None
    event_id, expected_author = proof
    runtime = locked.deps.runtime
    config, client = runtime.config, runtime.client
    target = request.response_envelope.target
    responder_id = locked.deps.matrix_full_id
    # Retain the original evidence through both dispatch vetoes and fixed reply settlement.
    observed = capture_room_dispatch_evidence(client, request.room_id, source_event_id=event_id) if client else None

    def authority(sender: str | None = None) -> bool:
        return (
            observed is not None
            and runtime.client is client
            and runtime.config is config
            and hooks.registry is registry
            and runtime.accepting_work
            and observed()
            and (
                sender is None
                or canonical_human_requester_id(sender, runtime.config, hooks.runtime_paths) == requester_id
            )
        )

    async def read_source(sender: str | None) -> ResolvedVisibleMessage | None:
        if not authority() or not await locked.request_remains_authorized(request) or not authority(sender):
            return None
        return await _read_unedited_source(locked, request.room_id, event_id)

    try:
        source = await read_source(expected_author)
    except Exception:
        # An unavailable optional proof must not postpone an otherwise admissible ordinary response.
        return None
    if (
        source is None
        or (expected_author is not None and source.sender != expected_author)
        or not authority(author := source.sender)
        or not _fresh_original(source, request, runtime)
        or (authored := _authored_source(source, author, responder_id)) is None
    ):
        return None
    text, mention_user_ids = authored
    source_authority = partial(authority, author)

    async def current() -> bool:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            return False
        try:
            live = await read_source(author)
            return (
                live is not None
                and live.timestamp == source.timestamp
                and _authored_source(live, author, responder_id) == authored
                and await locked.request_remains_authorized(request)
                and source_authority()
                and (task is None or not task.cancelling())
            )
        except Exception:
            # Optional proof must not turn a transient membership or event-read failure into an answer.
            return False

    model_name = resolve_turn_model(runtime.config, hooks.runtime_paths, model_scope, budget).model_name
    access = _Access(requester_id, hooks, runtime, model_scope, budget, model_name, current, source_authority)
    turn = AuthoredTurn(
        turn_id=request.turn_id,
        span_id=span_id,
        author_id=author,
        source_event_id=event_id,
        server_timestamp_ms=source.timestamp,
        revision=(0, event_id),
        text=text,
        agent_name=hooks.agent_name,
        agent_user_id=responder_id,
        model_name=model_name,
        room_id=target.room_id,
        thread_id=target.resolved_thread_id,
        mention_user_ids=mention_user_ids,
        _check=current,
        _authority=source_authority,
        _route=access.route,
        _complete=access.complete,
    )
    context = AuthoredTurnContext(
        **hooks.base_kwargs(EVENT_TURN_AUTHORED, correlation_id_for_request(request)),
        turn=turn,
        turn_id=turn.turn_id,
        _requester_id=requester_id,
    )
    offered, reply = await emit_authored_turn(registry, context)
    return AuthoredAdmission(turn, reply, config) if offered else None

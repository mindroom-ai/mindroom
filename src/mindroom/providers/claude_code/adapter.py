"""Serve Claude subscription models through Claude Code, with MindRoom owning history, tools, and approvals."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

from mindroom.llm.errors import ProviderError, WarmCacheUnavailableError
from mindroom.llm.messages import stable_serialize
from mindroom.llm.provider import ModelIdentity, TurnCompleted
from mindroom.llm.request_identity import plain_context_key, request_prefixes, v2_digest
from mindroom.providers.assistant_turn import TurnTimer
from mindroom.providers.claude_code.prompt import plan_continuation, rebuild_input
from mindroom.providers.claude_code.session import SESSIONS, require_profile
from mindroom.providers.claude_code.turn import ResultsOutrun, read_step
from mindroom.providers.extra_kwargs import settings_params
from mindroom.providers.tool_policy import disables_tools, is_one_off
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import plain_request_parts, route_request_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import Capabilities, ModelRequest, StreamEvent, TokenCounter
    from mindroom.providers.claude_code.session import LiveSession
    from mindroom.providers.claude_code.settings import ClaudeCodeSettings, ClaudeCodeTarget
    from mindroom.token_counting.requests import RequestParts

__all__ = ["ClaudeCodeProvider"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ClaudeCodeProvider:
    """A Claude model that the user's signed-in Claude Code answers for.

    ``scope`` names the conversation whose requests may continue one another's idle Claude Code process, or is None
    outside one.
    """

    identity: ModelIdentity
    capabilities: Capabilities
    settings: ClaudeCodeSettings
    storage_root: Path
    target: ClaudeCodeTarget
    scope: str | None
    # Claude Code keeps no history MindRoom relies on.
    native_history_route: ClassVar[None] = None

    @property
    def model_params(self) -> dict[str, Any]:
        """The route's JSON-safe, non-secret settings."""
        return settings_params(self.settings)

    @property
    def token_counter(self) -> TokenCounter:
        """Claude's tokenizer estimate, whatever the configured model id looks like."""
        return counter_for_model(self.identity, family="claude")

    def _token_parts(self, request: ModelRequest, start: int, parts: RequestParts) -> None:
        """Count the rendered prompt text and the schemas of tools the route offers."""
        messages = request.messages[start:]
        if messages or not start:
            system, blocks = rebuild_input(messages, self.identity.provider)
            parts.text(system)
            # Media are sized separately, before the renderer sees the messages.
            for block in blocks:
                parts.text(block["text"])
        if not start and not disables_tools(request.tool_choice):
            plain_request_parts(replace(request, messages=()), 0, parts)

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate a cold rebuild, or the rendered suffix for a size anchored on reported usage.

        A live continuation only sends new input; the estimate excludes Claude Code's own overhead.
        """
        return route_request_tokens(self.token_counter, request, start, self._token_parts)

    @property
    def cache_route_key(self) -> str:
        """Separate Claude Code routes by the conversation, executable, and launch settings."""
        identity = self.identity
        return v2_digest((identity.id, identity.provider, identity.endpoint, self._conversation, self.settings.effort))

    def context_key(self, request: ModelRequest) -> str:
        """Identify the tools and thinking policy a Claude Code process starts with."""
        flags = (request.tool_choice, request.overrides.omit_thinking_setting, request.overrides.prompt_cache)
        if disables_tools(request.tool_choice):
            request = replace(request, tools=())
        return plain_context_key(self.cache_route_key, request, flags=flags)

    @property
    def _launch_options(self) -> dict[str, Any]:
        """What every Claude Code process of this model starts with."""
        return {"model": self.identity.id, "effort": self.settings.effort}

    @property
    def _conversation(self) -> str:
        """Identify whose processes a request may continue or close: no request touches a process of another."""
        return stable_serialize([self.scope, str(self.storage_root), self.target.scope_key])

    async def _continuation(
        self,
        request: ModelRequest,
        tail: list[Message],
        session: LiveSession,
        *,
        fork: bool,
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]] | None:
        """Prepare and check a continuation without writing to the claimed process."""
        if not tail or session.answer is None or request.portable_replay or session.broken() is not None:
            return None
        plan = await asyncio.to_thread(plan_continuation, session.answer, tail, self.identity.provider, fork=fork)
        if plan is None:
            return None
        if self.target.explicit:
            await asyncio.to_thread(require_profile, self.target, self.identity.provider)
        results, blocks = plan
        await request.on_send({"model": self.identity.id, "mode": "continue", "results": results, "input": blocks})
        return plan if session.broken() is None else None

    async def _rebuild(self, request: ModelRequest, session: LiveSession | None) -> LiveSession:
        """Send the whole conversation to a fresh process, reusing the replaced process's slot if possible."""
        no_tools = disables_tools(request.tool_choice)
        tools = () if no_tools else request.tools
        messages = request.messages
        conversation = self._conversation
        try:
            system, blocks = await asyncio.to_thread(rebuild_input, messages, self.identity.provider)
            if not is_one_off(request):
                held = {call["id"] for message in messages for call in message.tool_calls or ()}
                session = SESSIONS.supersede(conversation, held, session)
            thinking = {"type": "adaptive", "display": "summarized"}
            session = await SESSIONS.start(
                provider=self.identity.provider,
                storage_root=self.storage_root,
                target=self.target,
                system=system,
                tools=tools,
                replaces=session,
                conversation=conversation,
                check_dispatch=request.check_dispatch,
                thinking=None if request.overrides.omit_thinking_setting else thinking,
                **self._launch_options,
            )
            sent = {"mode": "rebuild", "system": system, "tools": [tool.name for tool in tools], "input": blocks}
            await request.on_send({"model": self.identity.id, **sent})
            await session.send(blocks)
        except BaseException as error:
            if session is not None:
                SESSIONS.retire(session, error=error)
            raise
        return session

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:  # noqa: C901, PLR0912, PLR0915 - keep session ownership in one scope
        """Answer ``request`` with the process that waits for it, or with a new one given the whole conversation."""
        timer = TurnTimer()
        # The live process already read any notice in its prefix; hashing the history belongs off the event loop.
        prefixes = await asyncio.to_thread(request_prefixes, self, request, count_queued_notices=True)
        fork = request.overrides.warm_cache_only
        keep_idle = bool(self.scope) and not is_one_off(request)
        # A process rests under the identity of the request it answered, which precedes its answer in the next one.
        answered = max((i for i, message in enumerate(request.messages) if message.role == "assistant"), default=None)
        tail = [] if answered is None else list(request.messages[answered:])
        session = key = None
        if answered is not None and (prefix := prefixes[answered]) is not None:
            key = (self._conversation, prefix, tuple(call["id"] for call in tail[0].tool_calls or ()))
            session = SESSIONS.claim(key, require_unexpired=fork)
        # A process that went on without the results it waited for is replaced by one given the whole conversation.
        for continuation in (tail, []):
            restore = fork and session is not None
            owns_session = True
            failure: ProviderError | GeneratorExit | None = None
            try:
                plan = None if session is None else await self._continuation(request, continuation, session, fork=fork)
                if plan is None:
                    if fork:
                        reason = "no_matching_live_session"
                        raise WarmCacheUnavailableError(reason)
                    session = await self._rebuild(request, session)
                else:
                    assert session is not None
                    restore = False
                    results, blocks = plan
                    if results:
                        if blocks:
                            # Queue the directive before any result can release the waiting model.
                            await session.write_user(blocks)
                        session.bridge.resolve(results)
                    else:
                        await session.send(blocks)
                async for event in read_step(session, self.identity, timer, fork=fork):
                    answer = session.answer
                    # A process parked on tool calls waits for their results. A one-off request does not go idle.
                    if (
                        not fork
                        and isinstance(event, TurnCompleted)
                        and answer is not None
                        and (answer.calls or keep_idle)
                        and prefixes[-1] is not None
                    ):
                        # It rests before the turn is handed over, since the caller may stop reading there.
                        key = (self._conversation, prefixes[-1], answer.call_ids)
                        SESSIONS.rest(key, session)
                        owns_session = False
                    if fork and isinstance(event, TurnCompleted):
                        # A finished summary must not wait for CLI shutdown, which still holds the slot.
                        SESSIONS.retire(session, conversation=self._conversation)
                        owns_session = False
                    yield event
            except ResultsOutrun as error:
                failure = error
                if fork or plan is None:
                    raise
                # The process that starts over closes this one when it takes its slot, and no sooner.
                owns_session = False
            except (GeneratorExit, ProviderError) as error:
                failure = error
                raise
            else:
                return
            finally:
                if restore and key is not None and session is not None and session.broken() is None:
                    SESSIONS.rest(key, session, restore=True)
                elif owns_session and session is not None:
                    retirement = SESSIONS.retire(session, error=failure)
                    if fork or isinstance(failure, GeneratorExit):
                        # A guard retry can start as soon as aclose() returns.
                        await retirement

    async def preflight(self) -> None:
        """Start Claude Code as a request would, send it nothing, and close it, raising what a request would."""
        await SESSIONS.retire(
            await SESSIONS.start(
                provider=self.identity.provider,
                storage_root=self.storage_root,
                target=self.target,
                **self._launch_options,
            ),
        )

"""Serve GitHub Copilot models without entrusting the runtime with tools or durable history."""

from __future__ import annotations

import asyncio
import hashlib
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

from copilot import JsonRpcError
from copilot._jsonrpc import ProcessExitedError
from copilot.rpc import HandlePendingToolCallRequest
from copilot.session_events import ExternalToolRequestedData, SessionErrorData, SessionIdleData
from copilot.tools import tool_result_to_external_tool_text_result_for_llm

from mindroom.llm.errors import AuthenticationFailed, ProviderUnavailable
from mindroom.llm.messages import stable_serialize
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.request_identity import request_prefixes
from mindroom.providers.assistant_turn import TurnTimer
from mindroom.providers.errors import classify_provider_error
from mindroom.providers.extra_kwargs import settings_params
from mindroom.providers.github_copilot.prompt import plan_continuation, rebuild_input
from mindroom.providers.github_copilot.session import SESSIONS
from mindroom.providers.github_copilot.turn import read_step
from mindroom.providers.tool_policy import disables_tools
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import plain_request_parts, route_context_key, route_request_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from mindroom.llm.errors import ProviderError
    from mindroom.llm.messages import Message
    from mindroom.llm.provider import Capabilities, ModelIdentity, ModelRequest, StreamEvent, TokenCounter
    from mindroom.providers.github_copilot.session import LiveSession
    from mindroom.providers.github_copilot.settings import GitHubCopilotSettings
    from mindroom.token_counting.requests import RequestParts

__all__ = ["GitHubCopilotProvider"]


def _still_waiting(session: LiveSession) -> bool:
    """Drop late events; an error, unexpected idle, or new tool request makes the parked session stale."""
    while not session.queue.empty():
        event = session.queue.get_nowait()
        if isinstance(event, Exception) or (
            event.agent_id is None
            and isinstance(event.data, ExternalToolRequestedData | SessionErrorData | SessionIdleData)
        ):
            return False
    return True


def _rpc_failure(error: JsonRpcError, provider: str) -> ProviderError:
    """Classify runtime diagnostics without displaying them or chaining the original error."""
    detail = error.message.casefold().replace("_", " ")
    status = error.code if 400 <= error.code <= 599 else None
    if status == 402 or re.search(r"\b(?:402|quota)\b", detail):
        status, message = 402, "GitHub Copilot's account quota is exhausted."
    elif status in {401, 403} or re.search(
        r"\b(?:401|403|auth|authentication|authorization|unauthenticated|unauthorized|forbidden|entitlements?"
        r"|not (?:authorized|authenticated))\b",
        detail,
    ):
        status = 403 if status == 403 or re.search(r"\b(?:403|forbidden|entitlements?)\b", detail) else 401
        message = (
            "GitHub Copilot did not authorize the request. Check the configured account's sign-in and model access."
        )
        return AuthenticationFailed(message, provider=provider, status_code=status, provider_code=str(error.code))
    elif status == 429 or re.search(r"\b(?:429|rate[ -]?limit(?:ed|ing)?|too many requests)\b", detail):
        status, message = 429, "GitHub Copilot is rate limited. Try again shortly."
    else:
        message = "GitHub Copilot could not complete the request."
    return classify_provider_error(
        error.message,
        provider=provider,
        status_code=status,
        code=str(error.code),
        public_message=message,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class GitHubCopilotProvider:
    """Answer with a request-local runtime, which can be continued within the same conversation scope."""

    identity: ModelIdentity
    capabilities: Capabilities
    settings: GitHubCopilotSettings
    storage_root: Path
    cli_path: str | None
    scope: str | None
    invalid_token_source: str | None = None
    native_history_route: ClassVar[None] = None

    def _check_credentials(self) -> None:
        if self.invalid_token_source is not None:
            msg = f"GitHub Copilot could not read a non-empty token from {self.invalid_token_source}."
            raise AuthenticationFailed(msg, provider=self.identity.provider, status_code=401)

    @property
    def model_params(self) -> dict[str, Any]:
        """The route's JSON-safe, non-secret settings."""
        return settings_params(self.settings)

    @property
    def token_counter(self) -> TokenCounter:
        """Estimate with the selected model's family, not with a single tokenizer for Copilot."""
        return counter_for_model(self.identity)

    def _context_parts(self, request: ModelRequest, start: int, parts: RequestParts) -> None:
        plain_request_parts(request, start, parts)
        parts.flag([self.settings.reasoning_effort, request.tool_choice, request.overrides.omit_thinking_setting])

    def context_key(self, request: ModelRequest) -> str:
        """Identify the tools and settings the session was started with."""
        return route_context_key(self.identity, self.token_counter, request, self._context_parts)

    def _token_parts(self, request: ModelRequest, start: int, parts: RequestParts) -> None:
        if request.messages[start:] or not start:
            system, prompt, _ = rebuild_input(request.messages[start:], self.identity.provider)
            parts.text(system)
            parts.text(prompt)
        if not start and not disables_tools(request.tool_choice):
            plain_request_parts(replace(request, messages=()), 0, parts)

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate the cold prompt, or an uncounted suffix, excluding the runtime's own overhead."""
        return route_request_tokens(self.token_counter, request, start, self._token_parts)

    @property
    def _conversation(self) -> str:
        # A credentials change must not allow resumption with the preceding account's runtime.
        key = self.settings.api_key
        digest = hashlib.sha256(key.encode()).hexdigest() if key is not None else None
        return stable_serialize([self.scope, str(self.storage_root), self.cli_path, digest])

    async def _continue(self, request: ModelRequest, tail: Sequence[Message], session: LiveSession) -> bool:
        answer = session.answer
        if answer is None or tuple(session.requests) != answer.call_ids or not _still_waiting(session):
            return False
        plan = await asyncio.to_thread(plan_continuation, answer, tail, session.provider)
        if plan is None or not _still_waiting(session):
            return False
        results, prompt, attachments = plan
        pending = {
            call_id: HandlePendingToolCallRequest(
                request_id=session.requests[call_id],
                result=tool_result_to_external_tool_text_result_for_llm(result),
            )
            for call_id, result in results.items()
        }
        await request.on_send(
            {
                "model": self.identity.id,
                "mode": "continue",
                "results": {call_id: call.to_dict() for call_id, call in pending.items()},
                "input": prompt,
                "attachments": attachments,
            },
        )
        if not _still_waiting(session):
            return False
        for call in pending.values():
            try:
                response = await session.session.rpc.tools.handle_pending_tool_call(call)
            except JsonRpcError as error:
                if any(
                    text in error.message.casefold()
                    for text in ("not pending", "no pending", "not found", "already handled", "stale request")
                ):
                    return False
                raise
            if response.success is not True:
                return False
        if not pending:
            await session.session.send(prompt, attachments=attachments or None)
        return True

    def _superseded(self, request: ModelRequest, session: LiveSession | None) -> LiveSession | None:
        # A tool-free decision must not retire the conversation's sessions.
        if disables_tools(request.tool_choice):
            return session
        held = {call["id"] for message in request.messages for call in message.tool_calls or ()}
        stale = SESSIONS.superseded(self._conversation, held)
        if session is None and stale:
            session = stale.pop(0)
        for other in stale:
            SESSIONS.retire(other)
        return session

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Continue the matching conversation, or start fresh with a checkpoint of MindRoom's history."""
        self._check_credentials()
        timer = TurnTimer()
        prefixes = await asyncio.to_thread(request_prefixes, self, request, count_queued_notices=True)
        conversation = self._conversation
        answered = max((i for i, message in enumerate(request.messages) if message.role == "assistant"), default=None)
        tail = () if answered is None else request.messages[answered:]
        session = None
        if (
            (self.scope is not None or (tail and tail[0].tool_calls))
            and not request.portable_replay
            and answered is not None
            and (prefix := prefixes[answered]) is not None
        ):
            session = SESSIONS.claim((conversation, prefix, tuple(call["id"] for call in tail[0].tool_calls or ())))
        rests = False
        no_tools = disables_tools(request.tool_choice)
        try:
            if session is None or not await self._continue(request, tail, session):
                system, prompt, attachments = await asyncio.to_thread(
                    rebuild_input,
                    request.messages,
                    self.identity.provider,
                )
                session = self._superseded(request, session)
                session = await SESSIONS.start(
                    provider=self.identity.provider,
                    storage_root=self.storage_root,
                    model=self.identity.id,
                    system=system,
                    tools=() if no_tools else request.tools,
                    api_key=self.settings.api_key,
                    cli_path=self.cli_path,
                    reasoning_effort=None
                    if request.overrides.omit_thinking_setting
                    else self.settings.reasoning_effort,
                    replaces=session,
                )
                await request.on_send(
                    {
                        "model": self.identity.id,
                        "mode": "rebuild",
                        "system": system,
                        "tools": list(session.names),
                        "input": prompt,
                        "attachments": attachments,
                    },
                )
                await session.session.send(prompt, attachments=attachments or None)
            async for event in read_step(session, self.identity, timer):
                answer = session.answer
                if (
                    isinstance(event, TurnCompleted)
                    and answer is not None
                    and (answer.call_ids or (self.scope is not None and not no_tools))
                    and (prefix := prefixes[-1]) is not None
                ):
                    # Callers may stop reading at completion. Park before handing it over.
                    SESSIONS.rest((conversation, prefix, answer.call_ids), session)
                    rests = True
                yield event
        except ProcessExitedError:
            msg = "GitHub Copilot disconnected unexpectedly."
            raise ProviderUnavailable(msg, provider=self.identity.provider) from None
        except JsonRpcError as error:
            raise _rpc_failure(error, self.identity.provider) from None
        finally:
            if session is not None and not rests:
                SESSIONS.retire(session)

    async def preflight(self) -> None:
        """Verify account and model availability without sending a prompt."""
        self._check_credentials()
        await SESSIONS.preflight(
            provider=self.identity.provider,
            storage_root=self.storage_root,
            model=self.identity.id,
            api_key=self.settings.api_key,
            cli_path=self.cli_path,
            reasoning_effort=self.settings.reasoning_effort,
        )

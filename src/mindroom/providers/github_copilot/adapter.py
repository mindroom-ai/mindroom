"""Serve GitHub Copilot models without entrusting the runtime with tools or durable history."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

from copilot import JsonRpcError
from copilot._jsonrpc import ProcessExitedError
from copilot.rpc import HandlePendingToolCallRequest
from copilot.session_events import ExternalToolRequestedData, SessionErrorData, SessionIdleData
from copilot.tools import tool_result_to_external_tool_text_result_for_llm

from mindroom.llm.errors import AuthenticationFailed, ProviderError, ProviderUnavailable
from mindroom.llm.messages import stable_serialize
from mindroom.llm.provider import TurnCompleted
from mindroom.llm.request_identity import plain_context_key, request_prefixes, v2_digest
from mindroom.providers.assistant_turn import TurnTimer
from mindroom.providers.extra_kwargs import settings_params
from mindroom.providers.github_copilot.errors import attribute_document_rejection, classify_copilot_error
from mindroom.providers.github_copilot.prompt import plan_continuation, rebuild_input
from mindroom.providers.github_copilot.session import SESSIONS
from mindroom.providers.github_copilot.turn import read_step
from mindroom.providers.tool_policy import disables_tools, is_one_off
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import plain_request_parts, route_request_tokens

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from copilot.session import Attachment

    from mindroom.llm.messages import Message
    from mindroom.llm.provider import Capabilities, ModelIdentity, ModelRequest, StreamEvent, TokenCounter
    from mindroom.providers.github_copilot.prompt import Documents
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
    return classify_copilot_error(
        error.message,
        provider=provider,
        status_code=error.code if 400 <= error.code <= 599 else None,
        code=str(error.code),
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

    @property
    def cache_route_key(self) -> str:
        """Separate Copilot routes by scope, executable, account, and reasoning settings."""
        identity = self.identity
        return v2_digest(
            (identity.id, identity.provider, identity.endpoint, self._conversation, self.settings.reasoning_effort),
        )

    def context_key(self, request: ModelRequest) -> str:
        """Identify the tools and reasoning policy the session was started with."""
        flags = (request.tool_choice, request.overrides.omit_thinking_setting, request.overrides.prompt_cache)
        if disables_tools(request.tool_choice):
            request = replace(request, tools=())
        return plain_context_key(self.cache_route_key, request, flags=flags)

    def _token_parts(self, request: ModelRequest, start: int, parts: RequestParts) -> None:
        if request.messages[start:] or not start:
            system, prompt, _, _ = rebuild_input(request.messages[start:], self.identity.provider)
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

    async def _send(
        self,
        session: LiveSession,
        prompt: str,
        attachments: list[Attachment],
        documents: Documents,
        turn_id: str,
    ) -> None:
        try:
            await session.session.send(
                prompt,
                attachments=attachments or None,
                client_turn_id=turn_id if documents else None,
            )
        except JsonRpcError as error:
            raise attribute_document_rejection(
                _rpc_failure(error, session.provider),
                error.message,
                documents,
                self.cache_route_key,
            ) from None

    async def _continue(
        self,
        request: ModelRequest,
        tail: Sequence[Message],
        session: LiveSession,
        turn_id: str,
    ) -> Documents | None:
        answer = session.answer
        if answer is None or tuple(session.requests) != answer.call_ids or not _still_waiting(session):
            return None
        plan = await asyncio.to_thread(plan_continuation, answer, tail, session.provider)
        if plan is None or not _still_waiting(session):
            return None
        results, prompt, attachments, documents = plan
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
            return None
        for call in pending.values():
            try:
                response = await session.session.rpc.tools.handle_pending_tool_call(call)
            except JsonRpcError as error:
                if any(
                    text in error.message.casefold()
                    for text in ("not pending", "no pending", "not found", "already handled", "stale request")
                ):
                    return None
                raise
            if response.success is not True:
                return None
        if not pending:
            await self._send(session, prompt, attachments, documents, turn_id)
        return documents

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:  # noqa: C901 - keep session ownership in one scope
        """Continue the matching conversation, or start fresh with a checkpoint of MindRoom's history."""
        self._check_credentials()
        timer = TurnTimer(text_decode_only=True)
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
        closed_early = False
        no_tools = disables_tools(request.tool_choice)
        keep_idle = self.scope is not None and not is_one_off(request)
        turn_id = uuid4().hex
        try:
            documents = await self._continue(request, tail, session, turn_id) if session is not None else None
            if session is None or documents is None:
                system, prompt, attachments, documents = await asyncio.to_thread(
                    rebuild_input,
                    request.messages,
                    self.identity.provider,
                )
                if not is_one_off(request):
                    held = {call["id"] for message in request.messages for call in message.tool_calls or ()}
                    session = SESSIONS.supersede(conversation, held, session)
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
                    check_dispatch=request.check_dispatch,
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
                await self._send(session, prompt, attachments, documents, turn_id)
            async for event in read_step(
                session,
                self.identity,
                timer,
                documents=documents,
                turn_id=turn_id,
                route=self.cache_route_key,
            ):
                if request.stamp_inline_retry_route and isinstance(event, TurnCompleted):
                    event.message.meta = replace(event.message.meta, cache_routing=self.cache_route_key)
                answer = session.answer
                if (
                    isinstance(event, TurnCompleted)
                    and answer is not None
                    and (answer.call_ids or keep_idle)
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
        except GeneratorExit:
            closed_early = True
            raise
        finally:
            if session is not None and not rests:
                retirement = SESSIONS.retire(session)
                if closed_early:
                    # A guard retry can start as soon as aclose() returns.
                    await retirement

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

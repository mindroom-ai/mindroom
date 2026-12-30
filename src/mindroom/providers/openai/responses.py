"""The Responses API adapter for the OpenAI and Codex routes."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from json import JSONDecodeError, dumps
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override

import httpx2

from mindroom.background_tasks import wait_for_future_until_complete
from mindroom.llm.errors import (
    CLIENT_VIDEO_PROTOCOL_ERROR,
    CLIENT_VIDEO_UNSUPPORTED,
    ENCRYPTED_REPLAY_REJECTED,
    QUOTA_EXHAUSTED,
    AuthenticationFailed,
    CodexIncludedUsageExhausted,
    InvalidRequest,
    ProviderError,
    RateLimited,
    incomplete_stream_error,
)
from mindroom.llm.message_meta import MessageMeta
from mindroom.llm.provider import (
    NativeCompactionReplay,
    ReasoningDelta,
    StreamProgress,
    TextDelta,
    ToolCallReady,
    TurnCompleted,
    UsageReported,
    VideoReadBudget,
)
from mindroom.llm.request_context import apply_request_headers, has_bound_request_headers
from mindroom.llm.request_identity import v2_digest, wire_context_key
from mindroom.llm.usage import add_usage
from mindroom.model_defaults import CODEX_BASE_URL
from mindroom.native_compaction import native_compaction_route
from mindroom.providers.assistant_turn import ABNORMAL_STOP_REASONS, TurnTimer, cache_route_stamp, finished_turn
from mindroom.providers.extra_kwargs import sdk_request_body, settings_params
from mindroom.providers.openai.adapter_common import (
    SDKClients,
    native_tool_kind,
    raw_stream,
    reject_native_tools,
    request_settings,
    uses_openai_local_tokenizer,
    with_large_fields_untyped,
)
from mindroom.providers.openai.chat_wire import SDK_OPTION_KEYS
from mindroom.providers.openai.codex_auth import (
    borrow_managed_codex_login,
    codex_account_id,
    codex_login_owner,
    codex_session_headers,
    delete_codex_auth,
    login_required_error,
    reject_shared_codex_login,
    shared_login_required_error,
    without_codex_auth_headers,
)
from mindroom.providers.openai.codex_usage import (
    CodexUsageUnauthorized,
    codex_allowance_scope_key,
    invalidate_included_usage,
    observe_codex_response_headers,
    require_included_usage,
)
from mindroom.providers.openai.errors import (
    attribute_openrouter_file_rejection,
    client_video_tool_rejection,
    codex_inline_file_rejection,
    provider_error,
    rejected_media,
    sdk_failures,
)
from mindroom.providers.openai.live_image import LiveImageClient
from mindroom.providers.openai.replay_estimate import (
    responses_body_parts,
    responses_visual_patch_version,
)
from mindroom.providers.openai.response_replay import RESPONSE_OUTPUT_KEY, output_text, replay_safe_compaction
from mindroom.providers.openai.responses_wire import (
    ConversationDigest,
    ResponsesStream,
    ResponsesWire,
    is_heartbeat_event,
    replays_encrypted_state,
    request_replay,
    request_store,
    responses_request_kwargs,
    responses_stop_reason,
    usage_report,
)
from mindroom.providers.openai.video_protocol import (
    answer_video_batch,
    client_video_protocol_error,
    is_client_video_item,
    validate_video_batch,
)
from mindroom.providers.wire_options import merge_headers, non_secret_routing_headers
from mindroom.token_counting.families import counter_for_model
from mindroom.token_counting.requests import route_request_tokens
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.usage.limit_store import mark_codex_passive_stale, normalize_codex_scope_key, record_codex_headers

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from openai import AsyncOpenAI

    from mindroom.credentials.manager import CredentialsManager
    from mindroom.llm.provider import (
        Capabilities,
        ModelIdentity,
        ModelRequest,
        NativeHistoryRoute,
        StreamEvent,
        TokenCounter,
    )
    from mindroom.llm.usage import MessageMetrics, TokenCounts
    from mindroom.providers.openai.responses_wire import ResponsesEvent, ResponsesReplay, ResponsesTurnParts
    from mindroom.providers.openai.settings import ResponsesSettings
    from mindroom.providers.openai.video_protocol import VideoSource
    from mindroom.token_counting.requests import RequestParts

__all__ = ["CodexClientAuth", "ResponsesAdapter", "recover_sticky_replay"]

# OpenRouter's rejection of encrypted replay items that its routing keeps from the upstream that created them.
_STICKY_PROVIDER_ERROR = "can only be processed by the provider that created it"

_NON_CONTEXT_FIELDS = frozenset(
    {
        "input",
        "stream",
        "prompt_cache_options",  # The cache route already identifies these, excluding diagnostic comparisons.
        "previous_response_id",
        "max_output_tokens",
        "max_tool_calls",
        "temperature",
        "top_p",
        "metadata",
        "user",
        "truncation",
    },
)


def _contains_video_sample(exposed: str, replay: list[Any]) -> bool:
    """Reject verbatim media echoes before any result reaches history, approvals or logs."""
    for item in replay:
        if item.get("type") != "video_read_call_output" or not isinstance(media := item.get("output"), dict):
            continue
        urls = [frame["image_url"] for frame in media.get("frames", ())]
        if "audio" in media:
            urls.append(media["audio"]["audio_url"])
        if any(url.partition(",")[2] in exposed for url in urls):
            return True
    return False


class _RetryCodexLoginError(Exception):
    """Codex refused the access token before streaming, but there is a replacement to try."""


class _VideoHttpClient(httpx2.AsyncClient):
    """Admit each private video POST at send time and never follow redirects."""

    def __init__(self, inner: httpx2.AsyncClient, check_dispatch: Callable[[], None] | None) -> None:
        super().__init__(transport=httpx2.AsyncBaseTransport(), trust_env=False)
        self._inner = inner
        self._check_dispatch = check_dispatch

    @override
    async def send(self, request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
        if self._check_dispatch is not None:
            self._check_dispatch()
        kwargs["follow_redirects"] = False
        return await self._inner.send(request, **kwargs)


async def _handle_codex_rejection(
    error: Exception,
    client: AsyncOpenAI,
    auth: CodexClientAuth,
    *,
    refresh_login: bool,
    user_scoped: bool,
) -> None:
    from openai import AuthenticationError  # noqa: PLC0415 - keep the SDK out of module import time

    home, manager = auth.home, auth.manager
    if home is None or manager is None:
        return
    if not isinstance(error, CodexUsageUnauthorized) and (
        not isinstance(error, AuthenticationError) or not str(error.request.url).startswith(f"{CODEX_BASE_URL}/")
    ):
        return
    token = client.api_key
    if refresh_login:
        # An access token can be rejected before its local expiry; the refresh token may still work.
        await asyncio.to_thread(
            borrow_managed_codex_login,
            home,
            rejected_access_token=token,
            credentials_manager=manager,
            user_scoped=user_scoped,
        )
        raise _RetryCodexLoginError from None
    if not user_scoped:
        await asyncio.to_thread(reject_shared_codex_login, home, token, auth.owner, manager)
        raise shared_login_required_error() from None
    if await asyncio.to_thread(
        delete_codex_auth,
        Path(home),
        rejected_access_token=token,
        credentials_manager=manager,
    ):
        raise login_required_error() from None


def recover_sticky_replay(
    wire: ResponsesWire,
    settings: ResponsesSettings,
    request: ModelRequest,
    error: ProviderError,
) -> ModelRequest | None:
    """Return ``request`` without encrypted replay state after an OpenRouter sticky-upstream failure, else None.

    That failure is a rejection of the encrypted items, or a rate limit left after the transient retries, of a
    request that replayed such items. The resend keeps the request's routing preferences, whatever they are: one
    slug in ``provider.only`` can cover several endpoints, so it does not prove the items came from one. An
    authored ``input`` the body sends in place of the replay would go unchanged, so such a request is not resent.
    """
    sticky = error.code == ENCRYPTED_REPLAY_REJECTED or isinstance(error, RateLimited)
    if request.overrides.warm_cache_only or not sticky or settings.has_body_overrides(("input",)):
        return None
    if not replays_encrypted_state(request_replay(wire, request)):
        return None
    return replace(request, strip_encrypted_replay=True)


@dataclass(frozen=True, slots=True)
class CodexClientAuth:
    """The resolved home, credential codec, and login generation (once borrowed)."""

    home: str | None
    manager: CredentialsManager | None = None
    owner: str | None = None
    account_id: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ResponsesAdapter:
    """One model behind the OpenAI Responses API or the Codex endpoint."""

    identity: ModelIdentity
    capabilities: Capabilities
    wire: ResponsesWire
    settings: ResponsesSettings
    clients: SDKClients
    codex_auth: Callable[[], CodexClientAuth] | None = None
    client_auth: Callable[[AsyncOpenAI], CodexClientAuth | None] | None = None

    def _planned_codex_auth(self) -> CodexClientAuth | None:
        # Let dispatch surface auth failures so the fallback pipeline can handle them.
        if self.codex_auth is not None:
            with suppress(AuthenticationFailed):
                return self.codex_auth()
        return None

    def _planned_encrypted_owner(self) -> str | None:
        auth = self._planned_codex_auth()
        if auth is None or auth.manager is None:
            return None
        return codex_login_owner(codex_home=auth.home, credentials_manager=auth.manager)

    def _codex_home(self, auth: CodexClientAuth | None) -> str | None:
        if auth is None:
            return None
        return auth.home or ("~/.codex" if self.settings.auth_scope == "shared" else None)

    def _codex_store_key(self, auth: CodexClientAuth | None, allowance_scope: str | None) -> str:
        return allowance_scope or normalize_codex_scope_key(self._codex_home(auth), auth.owner if auth else None)

    def _record_codex_failure(
        self,
        failure: ProviderError,
        auth: CodexClientAuth | None,
        allowance_scope: str | None,
        error: Exception | None = None,
    ) -> None:
        limited = isinstance(failure, RateLimited) or failure.code == QUOTA_EXHAUSTED
        if self.wire.route != "codex" or not (limited or isinstance(failure, AuthenticationFailed)):
            return
        with suppress(Exception):
            store_key = self._codex_store_key(auth, allowance_scope)
            if limited and isinstance(headers := getattr(getattr(error, "response", None), "headers", None), Mapping):
                with suppress(Exception):
                    record_codex_headers(store_key, headers)
            mark_codex_passive_stale(store_key)

    @property
    def native_history_route(self) -> NativeHistoryRoute:
        """Responses keeps provider-side state, so every request carries its replay policy and compaction settings."""
        return self

    @property
    def model_params(self) -> dict[str, Any]:
        """The route's JSON-safe, non-secret settings."""
        return settings_params(self.settings)

    @property
    def cache_route_key(self) -> str:
        """Fingerprint the configured Responses route and its effective cache partition."""
        return self._cache_route_key(self._routing_headers())

    def _routing_headers(
        self,
        defaults: Mapping[str, Any] | None = None,
        auth: CodexClientAuth | None = None,
    ) -> dict[str, str]:
        settings = self.settings
        session = (
            codex_session_headers(settings.session_id) if self.wire.route == "codex" and settings.session_id else {}
        )
        account = None
        if defaults is None and self.codex_auth is not None:
            auth = self._planned_codex_auth()
        managed = auth is not None and auth.manager is not None
        if (
            auth is not None
            and defaults is None
            and (home := self._codex_home(auth)) is not None
            and (managed or "default_headers" not in (settings.client_params or {}))
            and (account := codex_account_id(codex_home=home, credentials_manager=auth.manager)) is not None
        ):
            session["ChatGPT-Account-ID"] = account
        headers = settings.routing_headers(defaults=defaults, session=session, merge_authored_defaults=managed)
        if managed:
            # Authored request headers cannot route a managed request to a different account.
            headers.pop("chatgpt-account-id", None)
            if defaults is not None:
                account = merge_headers(defaults).get("ChatGPT-Account-ID")
            if account:
                headers["chatgpt-account-id"] = account
        return headers

    def _cache_route_key(self, headers: Mapping[str, str]) -> str:
        return v2_digest(
            (
                self.identity.id,
                self.identity.provider,
                self.identity.endpoint,
                self.wire.route,
                *self.settings.routing_parts(
                    self.identity.id,
                    headers,
                    cache_key=self.settings.prompt_cache_key if self.wire.route == "codex" else None,
                ),
            ),
        )

    @property
    def token_counter(self) -> TokenCounter:
        """OpenAI's own endpoint and Codex serve OpenAI's models, which tiktoken counts; a proxy may serve any model."""
        return counter_for_model(
            self.identity,
            local_encoder=uses_openai_local_tokenizer(
                self.wire.route,
                self.identity.id,
                self.identity.endpoint,
                chat=False,
            ),
        )

    def native_compaction_settings(
        self,
        *,
        threshold: int | None,
        history_generation: str,
        allow_authored: bool,
    ) -> NativeCompactionReplay | None:
        """Return the replay settings of a request that wants compaction at ``threshold`` input tokens.

        Responses has no authored compaction policy MindRoom can replay, so ``allow_authored`` changes nothing;
        a route without native compaction, or no threshold, runs without it.
        """
        del allow_authored
        if threshold is None or not self.capabilities.native_compaction:
            return None
        # Native compaction is supported only on the public endpoints, so a route that has it has one.
        assert self.identity.endpoint is not None
        route = native_compaction_route(
            provider=self.identity.provider,
            model_id=self.identity.id,
            endpoint=self.identity.endpoint,
            history_generation=history_generation,
            protocol=self._planned_encrypted_owner(),
        )
        return NativeCompactionReplay(route=route, threshold=threshold)

    def _effective_model_id(self) -> str | None:
        """Return the model sent to Responses when the body does not let OpenRouter choose another."""
        # OpenRouter shares the "openai" wire kind and is the only route with a replay reset scope.
        return self.settings.sent_model_id(self.identity.id, openrouter=self.wire.reset_scope is not None)

    def request_tokens(self, request: ModelRequest, *, start: int = 0) -> int:
        """Estimate the model context ``request`` gives the model, from the body ``stream`` would send to replay it whole.

        A request that continues a stored response sends only what follows it, but the model reads the whole history.
        Images count by their visual patches on a model priced by them, read from each image's header; an image file
        that cannot be read is sent as the media fallback's note, so it counts the media allowance instead.
        """
        counter, scope = self.token_counter, self.wire.reset_scope
        encrypted_owner = self._planned_encrypted_owner()
        patch_version = responses_visual_patch_version(self._effective_model_id() or "")
        media_messages = None
        if self.wire.route == "codex" and request.native_compaction is not None:
            suffix = replace(request, messages=request.messages[start:]) if start else request
            media_messages = request_replay(self.wire, suffix, encrypted_owner=encrypted_owner).history
        size = partial(
            route_request_tokens,
            counter,
            request,
            start,
            partial(self._parts, encrypted_owner=encrypted_owner, patch_version=patch_version),
            reset_scope=scope,
            media_messages=media_messages,
        )
        if patch_version is None:
            return size()
        try:
            return size(keep_images=True)
        except InvalidRequest:
            return size()

    def context_key(self, request: ModelRequest) -> str | None:
        """Identify the instructions, tools, and settings the body ``stream`` sends for ``request``."""
        if self.settings.has_body_overrides(("input",)) or (
            self.wire.client_video and any(message.videos for message in request.messages)
        ):
            return None
        if self.settings.effective_body_field("conversation") is not None:
            # The server prepends hidden conversation history even during portable replay.
            return None
        cache_route_key = self.cache_route_key
        encrypted_owner = self._planned_encrypted_owner()
        if (
            not request.portable_replay
            and self.settings.has_body_overrides(("previous_response_id",))
            and (
                self.settings.effective_body_field("previous_response_id")
                or self._possible_replay(request, encrypted_owner=encrypted_owner).previous_response_id
            )
        ):
            # An authored continuation can point outside the typed history or detach a typed history suffix.
            return None
        rendered = replace(request, messages=(), portable_replay=True, compact_on_demand=False)
        body = sdk_request_body(self._request_kwargs(rendered), SDK_OPTION_KEYS)
        if request.native_compaction is not None:
            # The replay route identifies the prefix, not the threshold of a future checkpoint.
            if self.settings.has_body_overrides(("context_management",)):
                body["context_management"] = self.settings.effective_body_field("context_management")
            else:
                body.pop("context_management", None)
        flags = (
            request.native_compaction.route if request.native_compaction is not None else None,
            self.wire.explicit_breakpoint and self.settings.cache_system_prompt and request.overrides.prompt_cache,
            request.strip_encrypted_replay,
        )
        return wire_context_key(
            cache_route_key=cache_route_key,
            body={key: value for key, value in body.items() if key not in _NON_CONTEXT_FIELDS},
            request=request,
            flags=flags if encrypted_owner is None else (*flags, encrypted_owner),
        )

    def _parts(
        self,
        request: ModelRequest,
        start: int,
        parts: RequestParts,
        *,
        encrypted_owner: str | None,
        patch_version: tuple[int, int] | None,
    ) -> None:
        # Each message replays as its own items, so the answer at ``start`` and what follows it render alone, and only
        # a whole request counts the instructions, tools, and settings (``static``).
        original = self._possible_replay(request, encrypted_owner=encrypted_owner)
        rendered = replace(request, portable_replay=True, compact_on_demand=False)
        if start:
            rendered = replace(rendered, messages=request.messages[start:])
        kwargs, replay = self._request_args(rendered, encrypted_owner=encrypted_owner)
        responses_body_parts(
            sdk_request_body(kwargs, SDK_OPTION_KEYS),
            replay.history,
            parts,
            patch_version=patch_version,
            chained=original.previous_response_id is not None,
            static=not start,
        )

    def _possible_replay(self, request: ModelRequest, *, encrypted_owner: str | None) -> ResponsesReplay:
        # A bound route may still chain and carry server-side reasoning into the context. Only dispatch reads it.
        route = None if has_bound_request_headers() else self.cache_route_key
        return request_replay(self.wire, request, cache_route_key=route, encrypted_owner=encrypted_owner)

    def _marked(self, failure: ProviderError, *, dashboard: bool) -> None:
        """Sanitize dashboard errors or mark an OpenRouter rejection of encrypted replay."""
        if dashboard and isinstance(failure, AuthenticationFailed):
            failure.args = shared_login_required_error().args
            failure.code = None
            failure.provider_code = None
        elif (
            self.wire.reset_scope is not None
            and isinstance(failure, InvalidRequest)
            and (failure.status_code == 400 or failure.provider_code == "400")
            and _STICKY_PROVIDER_ERROR in str(failure).casefold()
        ):
            failure.code = ENCRYPTED_REPLAY_REJECTED

    def _request_args(
        self,
        request: ModelRequest,
        route: str | None = None,
        *,
        encrypted_owner: str | None,
        auth: CodexClientAuth | None = None,
        digest: ConversationDigest | None = None,
    ) -> tuple[dict[str, Any], ResponsesReplay]:
        replay = request_replay(
            self.wire,
            request,
            cache_route_key=route,
            encrypted_owner=encrypted_owner,
            digest=digest,
        )
        if route is not None and (self.wire.reset_scope is not None or self.wire.route == "codex"):
            replay = replace(replay, inline_file_ids={})
        return self._request_kwargs(request, replay, auth=auth), replay

    def _attribute_rejected_media(
        self,
        failure: ProviderError,
        error: Exception,
        kwargs: Mapping[str, Any],
        replay: ResponsesReplay,
        dispatch_route: str,
        *,
        track_inline_files: bool,
    ) -> None:
        if replay.videos and isinstance(failure, InvalidRequest) and client_video_tool_rejection(error):
            failure.code = CLIENT_VIDEO_UNSUPPORTED
            failure.client_video_rejection_route = dispatch_route
            return
        learning_route = dispatch_route if track_inline_files else None
        if self.wire.reset_scope is not None and attribute_openrouter_file_rejection(
            failure,
            sdk_request_body(kwargs, SDK_OPTION_KEYS),
            replay.inline_file_ids,
            identity=self.identity,
            learning_route=learning_route,
        ):
            return
        if self.wire.route == "codex" and isinstance(failure, InvalidRequest) and replay.inline_file_ids is not None:
            inline = codex_inline_file_rejection(
                error,
                failure,
                sdk_request_body(kwargs, SDK_OPTION_KEYS),
                replay.inline_file_ids,
                learning_route=learning_route,
            )
            failure.inline_file_rejection = inline
            if inline is not None and inline.ids:
                return
        failure.rejected_media = rejected_media(
            error,
            kwargs,
            replay.history[replay.sent_from :],
            chat=False,
            provider=self.identity.provider,
            endpoint=self.identity.endpoint,
            typed_content=not self.settings.has_body_overrides(("input",)),
        )

    def _request_kwargs(
        self,
        request: ModelRequest,
        replay: ResponsesReplay | None = None,
        *,
        auth: CodexClientAuth | None = None,
    ) -> dict[str, Any]:
        if auth is None:
            auth = self._planned_codex_auth()
        return responses_request_kwargs(
            model_id=self.identity.id,
            request=request,
            settings=request_settings(self.settings, request.overrides, self.capabilities),
            wire=self.wire,
            provider=self.identity.provider,
            replay=replay,
            codex_home=self._codex_home(auth),
        )

    async def _before_send(
        self,
        request: ModelRequest,
        client: AsyncOpenAI,
        auth: CodexClientAuth | None,
        *,
        force_fresh: bool,
    ) -> tuple[str | None, int]:
        """Admit the exact selected login before the attempt is counted as dispatched."""
        scope = (
            codex_allowance_scope_key(auth.home, auth.owner) if auth is not None and auth.manager is not None else None
        )
        if not self.settings.require_included_usage:
            if self.wire.route == "codex":
                invalidate_included_usage(scope)
            return None, 0
        if auth is None or auth.manager is None:
            raise login_required_error()
        fresh = force_fresh or request.force_fresh_allowance or request.overrides.transient_retries == "caller"
        try:
            generation = await require_included_usage(
                client.api_key,
                auth.account_id,
                provider=self.identity.provider,
                deadline_error=request.deadline_error,
                scope_key=scope,
                force_fresh=fresh,
            )
        except CodexIncludedUsageExhausted as failure:
            # The borrowed snapshot can outlive a reconnect; do not install its cooldown on the replacement.
            if (recovered := failure.allowance_recovered) is None or recovered():
                raise
            # A deadline can report this denial before validation finishes, but it must not cache it.
            failure.allowance_recovered = lambda: True
            deadline = request.deadline_error
            if deadline is not None:
                deadline.error = failure
            try:
                current_owner = await asyncio.to_thread(
                    codex_login_owner,
                    codex_home=auth.home,
                    credentials_manager=auth.manager,
                )
            except asyncio.CancelledError:
                deadline = None  # Leave the verified denial armed for the deadline owner.
                raise
            finally:
                if deadline is not None:
                    deadline.error = None
            if auth.owner == current_owner:
                failure.allowance_recovered = recovered
            raise
        return scope, generation

    async def _streamed(
        self,
        client: AsyncOpenAI,
        kwargs: dict[str, Any],
        accumulator: ResponsesStream,
        timer: TurnTimer,
        auth: CodexClientAuth | None,
        allowance_scope: str | None,
        allowance_generation: int,
    ) -> AsyncIterator[StreamEvent]:
        sdk_stream = await client.responses.create(**with_large_fields_untyped(kwargs, ("input", "tools")))
        try:
            if self.wire.route == "codex":
                headers = getattr(getattr(sdk_stream, "response", None), "headers", None)
                if isinstance(headers, Mapping):
                    with suppress(Exception):
                        record_codex_headers(self._codex_store_key(auth, allowance_scope), headers)
                    observe_codex_response_headers(allowance_scope, headers, generation=allowance_generation)
            async for frame in raw_stream(sdk_stream):
                if is_heartbeat_event(frame):
                    continue
                event = cast("ResponsesEvent", frame)
                if (
                    timer.first_decode_at is not None
                    and event.get("type") == "response.output_item.added"
                    and isinstance(item := event.get("item"), Mapping)
                    and item.get("type") == "reasoning"
                ):
                    timer.decode_unreliable = True
                if (usage := usage_report(event)) is not None:
                    yield usage
                for delta in timer.chunk(accumulator.add(event)):
                    yield delta
                if accumulator.capture_video and accumulator.ended:
                    return
        finally:
            await sdk_stream.close()

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Send one Responses request and yield its deltas, usage, and finished turn."""
        codex = self.wire.route == "codex"
        # Keep the original cache partition for the warm-cache guard, including across a forced refresh.
        static = await asyncio.to_thread(self._routing_headers) if codex else self._routing_headers()
        for refresh_login in (True, False):
            try:
                stream = self._stream_once(request, static, refresh_login=refresh_login)
                async with closing_async_stream(stream):
                    async for event in stream:
                        yield event
            except _RetryCodexLoginError:
                continue
            else:
                return

    async def _responses_stream_accumulator(
        self,
        request: ModelRequest,
        replay: ResponsesReplay,
        *,
        encrypted_owner: str | None,
        digest: ConversationDigest | None,
    ) -> ResponsesStream:
        store = request_store(self.wire, request)
        # Stored replay cannot project away a checkpoint, so the checked prefix is also the prefix of this stamp.
        stamped = "" if digest is None else await asyncio.to_thread(digest.through, request.messages)
        return ResponsesStream(
            provider=self.identity.provider,
            store=store,
            portable_replay=request.portable_replay,
            native_compaction=request.native_compaction,
            compact_on_demand=request.compact_on_demand,
            conversation_digest=stamped,
            sent_messages=replay.history[replay.sent_from :],
            encrypted_replay_reset=self.wire.reset_scope if request.strip_encrypted_replay else None,
            encrypted_owner=encrypted_owner,
            reject_client_video=self.wire.client_video or request._reject_client_video_calls,
        )

    async def _stream_video(  # noqa: C901, PLR0912, PLR0915 - own each POST's usage, visibility and cleanup together
        self,
        client: AsyncOpenAI,
        kwargs: dict[str, Any],
        request: ModelRequest,
        sources: dict[str, VideoSource],
        timer: TurnTimer,
    ) -> AsyncIterator[StreamEvent]:
        """Send one logical request, keeping every paired client result inside its stateless wire replay."""
        budget = request._video_budget if request._video_budget is not None else VideoReadBudget()
        original: list[Any] = kwargs["input"]
        replay = list(original)
        usage = None
        request_tokens: list[TokenCounts] = []
        provider = self.identity.provider
        post = 0
        while True:  # Each native batch spends a read or uses the single exhaustion grace batch.
            post += 1
            body = {**kwargs, "input": replay}
            accumulator = ResponsesStream(
                provider=provider,
                store=False,
                portable_replay=True,
                native_compaction=None,
                conversation_digest="",
                capture_video=True,
            )
            events = self._streamed(client, body, accumulator, timer, None, None, 0)
            async with closing_async_stream(events):
                async for event in events:
                    if isinstance(event, UsageReported):
                        request_tokens.append(event.usage.tokens)
                        usage = add_usage(usage, replace(event.usage, context_unavailable=True))
                        assert usage is not None
                        yield replace(event, usage=usage, request_tokens=tuple(request_tokens))
                    elif isinstance(event, TextDelta | ReasoningDelta):
                        # The stream guard sees real activity and repetition without publishing the hidden text.
                        yield StreamProgress(
                            produced_work=True,
                            tool_args=event.text,
                            tool_call_key=f"video:{post}:{type(event).__name__}",
                        )
                    elif isinstance(event, ToolCallReady):
                        yield StreamProgress(produced_work=True)
                    elif isinstance(event, StreamProgress) and event.tool_args:
                        yield replace(event, tool_call_key=f"video:{post}:args:{hash(event.tool_call_key)}")
                    else:
                        yield event
            if not accumulator.ended:
                raise incomplete_stream_error(provider=provider)
            parts = accumulator.finish()
            output = accumulator.video_output
            has_video = any(map(is_client_video_item, output))
            if parts.status != "completed":
                if has_video:
                    raise client_video_protocol_error(provider)
                break
            calls = validate_video_batch(output, replay[len(original) :], sources, provider)
            if not has_video:
                break
            # No outer retry or route change may restart work after we consume a native batch.
            yield StreamProgress(commits=True, produced_work=True)
            paired = asyncio.create_task(answer_video_batch(calls, budget, provider))
            try:
                while not (await asyncio.wait((paired,), timeout=0.5))[0]:
                    yield StreamProgress(produced_work=True)
                results = paired.result()
            finally:
                if not paired.done():
                    paired.cancel()
                    await wait_for_future_until_complete(asyncio.gather(paired, return_exceptions=True))
            replay.extend(
                replay_safe_compaction(item)
                for item in output
                if item.get("type") != "reasoning"
                or (isinstance(item.get("encrypted_content"), str) and item["encrypted_content"])
            )
            replay.extend(results)

        for event in self._finish_video(parts, output, replay[len(original) :], sources, usage, request_tokens, timer):
            yield event

    def _finish_video(
        self,
        parts: ResponsesTurnParts,
        output: list[dict[str, Any]],
        replay: list[Any],
        sources: dict[str, VideoSource],
        usage: MessageMetrics | None,
        request_tokens: list[TokenCounts],
        timer: TurnTimer,
    ) -> Iterator[StreamEvent]:
        """Release only the canonical nonnative answer, with no video-dependent history or anchor."""
        # Retain only hosted discovery that may be required to replay a normal function result.
        discoveries = [
            item
            for item in (*replay, *output)
            if parts.tool_calls and item.get("type") in ("tool_search_call", "tool_search_output")
        ]
        content = output_text(output) if parts.status == "completed" else parts.content
        exposed = dumps((content, parts.tool_calls, discoveries))
        if any(ref in exposed for ref in sources) or _contains_video_sample(exposed, replay):
            raise client_video_protocol_error(
                self.identity.provider,
                "The provider returned private video input instead of an answer.",
            )
        stop = responses_stop_reason(parts)
        timer.decode_unreliable = True
        if content:
            yield TextDelta(content)
        for call in parts.tool_calls:
            yield ToolCallReady(call)
        yield from finished_turn(
            self.identity,
            timer,
            content=content,
            tool_calls=parts.tool_calls,
            provider_data={RESPONSE_OUTPUT_KEY: discoveries} if discoveries else None,
            meta=MessageMeta(attempt_rewritten=True),
            usage=usage,
            stop_reason=stop,
            raw_stop_reason=stop if stop in ABNORMAL_STOP_REASONS else None,
            request_tokens=tuple(request_tokens),
        )

    async def _stream_once(  # noqa: C901, PLR0912, PLR0915 - own admission, SDK recovery and cleanup in one attempt
        self,
        request: ModelRequest,
        static: Mapping[str, str],
        *,
        refresh_login: bool,
    ) -> AsyncIterator[StreamEvent]:
        if request.compact_on_demand and not self.capabilities.native_compaction_on_demand:
            msg = "This Responses route does not support on-demand compaction."
            raise ValueError(msg)
        timer = TurnTimer(text_decode_only=True)
        _, injected = apply_request_headers({})
        kwargs: dict[str, Any] = {}
        replay, client = None, None
        auth = None
        managed = False
        allowance_scope: str | None = None
        completed = False
        # Even a preflight failure spends the image; login recovery and retries are text-only.
        current = request.live_vision.claim() if request.live_vision is not None else None
        live_client = None
        private_video = False
        personal = self.settings.auth_scope == "user"
        try:
            client = await self.clients.client()
            auth = self.client_auth(client) if self.client_auth is not None else None
            managed = auth is not None and auth.manager is not None
            headers = self._routing_headers(client.default_headers, auth)
            encrypted_owner = auth.owner if auth is not None else None
            routing_injected = without_codex_auth_headers(injected) if managed else injected
            headers |= non_secret_routing_headers(routing_injected, dynamic=True, tracked=headers)
            dispatched = self._cache_route_key(headers)
            cache_routing = cache_route_stamp(
                self._cache_route_key(static),
                dispatched,
                warm_only=request.overrides.warm_cache_only,
            )
            # Keep the actual route of a Codex login or an inline-file retry even when it matches the configured one.
            if self.wire.route == "codex" or request.stamp_inline_retry_route:
                cache_routing = dispatched
            digest = None if request_store(self.wire, request) is False else ConversationDigest()
            kwargs, replay = await asyncio.to_thread(
                self._request_args,
                request,
                dispatched,
                encrypted_owner=encrypted_owner,
                auth=auth,
                digest=digest,
            )
            private_video = bool(replay.videos)
            if self.wire.reset_scope is not None:
                reject_native_tools(
                    request.tool_choice,
                    native_tool_kind(kwargs, self.identity.id),
                    provider=self.identity.provider,
                )
            if injected:
                kwargs["extra_headers"] = merge_headers(kwargs.get("extra_headers"), injected)
            if managed and (extra := without_codex_auth_headers(kwargs.pop("extra_headers", None))):
                kwargs["extra_headers"] = extra
            accumulator = None
            if not private_video:
                accumulator = await self._responses_stream_accumulator(
                    request,
                    replay,
                    encrypted_owner=encrypted_owner,
                    digest=digest,
                )
            allowance_scope, generation = await self._before_send(request, client, auth, force_fresh=not refresh_login)
            await request.on_send(sdk_request_body(kwargs, SDK_OPTION_KEYS))
            http_client = _VideoHttpClient(client._client, request.check_dispatch) if private_video else client._client
            if current is not None and self.capabilities.live_screen:
                live_client = LiveImageClient(http_client, current, self.identity.provider)
                http_client = live_client
            if http_client is not client._client:
                # with_options rereads OPENAI_CUSTOM_HEADERS, including a foreign Codex account ID.
                admitted_headers = client._custom_headers
                client = client.with_options(http_client=http_client, max_retries=0)
                client._custom_headers = admitted_headers
            if replay.videos:
                events = self._stream_video(client, kwargs, request, replay.videos, timer)
            else:
                assert accumulator is not None
                events = self._streamed(client, kwargs, accumulator, timer, auth, allowance_scope, generation)
            async with closing_async_stream(events):
                async for event in events:
                    if (
                        isinstance(event, TurnCompleted)
                        and live_client is not None
                        and live_client.sent
                        and event.stop_reason in ("end", "tool_use")
                    ):
                        yield replace(event, live_image_received=True)
                    else:
                        yield event
        except sdk_failures() as error:
            failure = provider_error(error, provider=self.identity.provider, endpoint=self.identity.endpoint)
            self._record_codex_failure(failure, auth, allowance_scope, error)
            if isinstance(failure, AuthenticationFailed) and client is not None and auth is not None:
                await _handle_codex_rejection(
                    error,
                    client,
                    auth,
                    refresh_login=refresh_login,
                    user_scoped=personal,
                )
            self._marked(failure, dashboard=managed and not personal)
            if replay is not None:
                self._attribute_rejected_media(
                    failure,
                    error,
                    kwargs,
                    replay,
                    dispatched,
                    track_inline_files=request.rejected_inline_files is not None,
                )
            if not private_video and (live_client is None or not live_client.attempted):
                raise failure from (None if managed else error)
            private_failure = failure
        except ProviderError as failure:
            if isinstance(failure, CodexUsageUnauthorized) and client is not None and auth is not None:
                # The usage probe already demoted passive readings for the rejected login.
                await _handle_codex_rejection(failure, client, auth, refresh_login=refresh_login, user_scoped=personal)
            else:
                self._record_codex_failure(failure, auth, allowance_scope)
            self._marked(failure, dashboard=managed and not personal)
            if not private_video and (live_client is None or not live_client.attempted):
                raise
            private_failure = failure
        except (JSONDecodeError, UnicodeDecodeError):
            # The SDK's SSE decoder retains the undecodable frame on the exception itself.
            if not private_video and (live_client is None or not live_client.attempted):
                raise
            private_failure = None
        else:
            if accumulator is None or not accumulator.ended:
                # The video stream owns its completion; an unfinished ordinary stream has no turn.
                return
            parts = accumulator.finish()
            stop_reason = responses_stop_reason(parts)
            completed = parts.status == "completed" and stop_reason not in ABNORMAL_STOP_REASONS
            received = live_client is not None and live_client.sent
            for event in finished_turn(
                self.identity,
                timer,
                content=parts.content,
                reasoning=parts.reasoning,
                tool_calls=parts.tool_calls,
                # Do not keep opaque provider replay state from a turn containing a screen.
                provider_data=None if received else parts.provider_data,
                meta=replace(parts.meta, cache_routing=cache_routing) if cache_routing is not None else parts.meta,
                usage=parts.usage,
                stop_reason=stop_reason,
                raw_stop_reason=(
                    ("refusal" if stop_reason == "refusal" else parts.incomplete_reason or parts.status)
                    if stop_reason in ABNORMAL_STOP_REASONS
                    else None
                ),
            ):
                if received and completed and isinstance(event, TurnCompleted):
                    yield replace(event, live_image_received=True)
                else:
                    yield event
            return
        finally:
            if allowance_scope is not None and not completed:
                invalidate_included_usage(allowance_scope)
        # Keep the failure class and status, not provider echoes or transport frames. Raising inside
        # the handler, even with `from None`, would retain the original request via __context__.
        msg = "The client video request failed." if private_video else "The live screen request failed."
        if private_failure is None:
            raise ProviderError(msg, provider=self.identity.provider)
        if private_failure.code != CLIENT_VIDEO_PROTOCOL_ERROR:
            private_failure.args = (msg,)
        private_failure.provider_code = None
        private_failure.__cause__ = private_failure.__context__ = None
        raise private_failure.with_traceback(None)

"""Claude Agent SDK-backed tools for persistent coding sessions."""

from __future__ import annotations

import asyncio
import collections
import typing
from contextvars import Context
from dataclasses import dataclass, field, replace
from hashlib import sha256
from time import monotonic
from typing import TYPE_CHECKING, ClassVar, Literal, get_args
from uuid import uuid4

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
    UserMessage,
)

from mindroom.background_tasks import create_background_task, wait_for_background_tasks
from mindroom.claude_sdk_process import ClaudeProcess, user_message
from mindroom.config.main import Config  # noqa: TC001  # resolved by tool contract introspection
from mindroom.helper_usage import HelperUsageOwner, get_helper_usage_owner, record_helper_usage
from mindroom.llm.usage import HelperUsage, MessageMetrics, RunMetrics, TokenCounts
from mindroom.logging_config import get_logger
from mindroom.providers.names import ROUTE_PROVIDERS
from mindroom.runtime_shutdown import close_at_process_shutdown
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_call, current_requester_id, get_tool_runtime_context
from mindroom.tool_system.native_helpers import validate_action_params

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["ClaudeAgentTools"]

_PermissionMode = Literal["default", "acceptEdits", "plan", "bypassPermissions"]
_WriteAction = Literal["start", "send", "interrupt", "end"]
_WRITE_ALLOWED: dict[str, frozenset[str]] = {
    "start": frozenset({"session_label", "resume", "fork_session"}),
    "send": frozenset({"prompt", "session_label", "resume", "fork_session"}),
    "interrupt": frozenset({"session_label"}),
    "end": frozenset({"session_label"}),
}
_VALID_PERMISSION_MODES: tuple[_PermissionMode, ...] = get_args(_PermissionMode)
_DEFAULT_PERMISSION_MODE: _PermissionMode = "default"
_DEFAULT_SESSION_TTL_MINUTES = 60
_DEFAULT_MAX_SESSIONS = 200
_MIN_SESSION_TTL_SECONDS = 60
# As often as the shortest TTL, so an idle session closes at most that long after its TTL passed.
_SWEEP_INTERVAL_SECONDS = _MIN_SESSION_TTL_SECONDS
_MAX_STDERR_LINES = 12

logger = get_logger(__name__)
_SYNTHETIC_MODEL = "<synthetic>"
_NO_TEXT = "Claude session completed without text output."
_NO_SCOPE = "Claude sessions require a resolved agent and conversation."
_NO_SESSION = "No active Claude session for this conversation and label."


def _parse_csv_list(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def _normalize_permission_mode(permission_mode: str | None) -> _PermissionMode:
    if not permission_mode:
        return _DEFAULT_PERMISSION_MODE
    normalized = permission_mode.strip()
    if normalized not in _VALID_PERMISSION_MODES:
        return _DEFAULT_PERMISSION_MODE
    return normalized


def _parse_int(value: int | None, *, default: int, minimum: int) -> int:
    if value is None:
        return default
    return max(minimum, value)


@dataclass(frozen=True, slots=True)
class _SessionScope:
    """The exact agent and its canonical state owner (paths can normalize distinct names alike)."""

    agent_name: str
    state_root: Path
    is_private: bool


@dataclass(frozen=True, slots=True)
class _SessionKey:
    scope: _SessionScope
    conversation_id: str
    label: str


@dataclass
class _ClaudeSessionState:
    """Runtime state for one persistent Claude coding session."""

    key: _SessionKey
    process: ClaudeProcess
    model: str | None
    destination_fingerprint: str = field(repr=False)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    created_at: float = field(default_factory=monotonic)
    last_used_at: float = field(default_factory=monotonic)
    ttl_seconds: int = _DEFAULT_SESSION_TTL_MINUTES * 60
    claude_session_id: str | None = None
    stderr_lines: collections.deque[str] = field(
        default_factory=lambda: collections.deque(maxlen=_MAX_STDERR_LINES),
    )
    # The conversation and requester of the latest call, toward which the turns it reads, or leaves unread, count.
    usage_owner: HelperUsageOwner | None = None
    requester_id: str | None = None


@dataclass
class _ClaudeTurn:
    """One Claude Code turn: its text, the responses of its main conversation by message id, and its result."""

    text_parts: list[str] = field(default_factory=list)
    responses: dict[str, AssistantMessage] = field(default_factory=dict)
    result: ResultMessage | None = None
    has_private_diagnostic: bool = False


class _ClaudeSessionManager:
    """Process-wide manager for persistent ClaudeSDKClient sessions."""

    def __init__(self) -> None:
        self._sessions: dict[_SessionKey, _ClaudeSessionState] = {}
        self._lock = asyncio.Lock()
        self._sweep: asyncio.Task[None] | None = None

    async def get_or_create(
        self,
        session_key: _SessionKey,
        options: ClaudeAgentOptions,
        fingerprint: str,
        *,
        ttl_seconds: int,
        max_sessions: int,
    ) -> tuple[_ClaudeSessionState, bool]:
        """Reuse a session for the same key and destination, or start a replacement."""
        closing = self._close_many([])
        try:
            async with self._lock:
                existing = self._sessions.get(session_key)
                if existing is not None and existing.destination_fingerprint == fingerprint:
                    existing.last_used_at = monotonic()
                    existing.ttl_seconds = ttl_seconds
                    return existing, False

                # Removed sessions close while this one starts, so a shutdown meanwhile waits for their closes.
                retired = [self._sessions.pop(session_key)] if existing is not None else []
                closing = self._close_many(retired + self._evict_if_needed_locked(session_key.scope, max_sessions))

                session = _ClaudeSessionState(
                    key=session_key,
                    process=await ClaudeProcess.open(options),
                    model=options.model,
                    destination_fingerprint=fingerprint,
                    ttl_seconds=ttl_seconds,
                )
                self._sessions[session_key] = session
                if self._sweep is None or self._sweep.done():
                    self._sweep = create_background_task(
                        self._sweep_idle(),
                        name="claude_session_sweep",
                        context=Context(),
                    )
                return session, True
        finally:
            await closing

    async def close(self, session_key: _SessionKey) -> bool:
        """Close and remove a session by key."""
        async with self._lock:
            session = self._sessions.pop(session_key, None)
        if session is None:
            return False
        await self._close_many([session])
        return True

    async def close_session(self, session: _ClaudeSessionState) -> None:
        """Close and remove ``session`` unless it has already left the manager, where a newer one may share its key."""
        async with self._lock:
            if self._sessions.get(session.key) is not session:
                return
            del self._sessions[session.key]
        await self._close_many([session])

    async def get(self, session_key: _SessionKey) -> _ClaudeSessionState | None:
        """Get a session by key."""
        async with self._lock:
            session = self._sessions.get(session_key)
            if session is not None:
                session.last_used_at = monotonic()
            return session

    async def close_all(self) -> None:
        """Close every session no call is using, and wait for every close under way, so each counts its unread turns.

        Sessions that a call still uses or is still opening, such as an API request's that shutdown leaves running, end
        with the process; the manager's lock is not taken, because opening a session holds it.
        """
        idle = [session for session in self._sessions.values() if not session.lock.locked()]
        for session in idle:
            del self._sessions[session.key]
        await self._close_many(idle)
        # Closes that started earlier, such as the idle sweep's, finish too.
        await wait_for_background_tasks(owner=self)

    async def _sweep_idle(self) -> None:
        """Close each session idle past its TTL, whether or not calls still come, while the manager holds any."""
        while self._sessions:
            await asyncio.sleep(_SWEEP_INTERVAL_SECONDS)
            async with self._lock:
                expired = self._collect_expired_locked()
            await self._close_many(expired)

    def _collect_expired_locked(self) -> list[_ClaudeSessionState]:
        now = monotonic()
        expired_keys = [
            key
            for key, session in self._sessions.items()
            # Never expire an in-flight session; it will be re-evaluated once idle.
            if now - session.last_used_at > session.ttl_seconds and not session.lock.locked()
        ]
        return [self._sessions.pop(key) for key in expired_keys]

    def _evict_if_needed_locked(self, scope: _SessionScope, max_sessions: int) -> list[_ClaudeSessionState]:
        evicted: list[_ClaudeSessionState] = []
        while True:
            scope_sessions = [key for key in self._sessions if key.scope == scope]
            if len(scope_sessions) < max_sessions:
                break
            evictable_sessions = [key for key in scope_sessions if not self._sessions[key].lock.locked()]
            if not evictable_sessions:
                # Avoid stalling new requests on active session locks.
                break
            oldest_key = min(evictable_sessions, key=lambda key: self._sessions[key].last_used_at)
            evicted.append(self._sessions.pop(oldest_key))
        return evicted

    def _close_many(self, sessions: list[_ClaudeSessionState]) -> asyncio.Future[list[None]]:
        """Start closing sessions that have left the manager, on tasks of their own that a stopped caller cannot cut short.

        Return a future that ends once every close has.
        """
        closes = [
            create_background_task(_close(session), name="claude_session_close", owner=self) for session in sessions
        ]
        return asyncio.shield(asyncio.gather(*closes))


async def _close(session: _ClaudeSessionState) -> None:
    """Stop the session's client once no call reads it, then count the complete turns no call read.

    Such a turn is, for example, a stopped call's answer.
    """
    async with session.lock:
        await session.process.close()
        turn = _ClaudeTurn()
        while not session.process.messages.empty():
            message = session.process.messages.get_nowait()
            if isinstance(message, AssistantMessage):
                _add_response(turn, message)
            elif isinstance(message, ResultMessage):
                turn.result = message
                await _record_turn_usage(turn, session.model, session.usage_owner, session.requester_id)
                turn = _ClaudeTurn()


def _input_counts(usage: dict[str, typing.Any]) -> TokenCounts:
    """Return the input and cache counters one Claude Code usage report gives."""
    return TokenCounts(
        input_tokens=usage.get("input_tokens") or 0,
        cache_read_tokens=usage.get("cache_read_input_tokens") or 0,
        cache_write_tokens=usage.get("cache_creation_input_tokens") or 0,
    )


def _add_response(turn: _ClaudeTurn, message: AssistantMessage) -> None:
    """Keep ``message`` as one of the turn's main-conversation responses, whose usage it reports."""
    # Placeholder messages, such as a request that failed every retry, name no real model.
    if message.parent_tool_use_id is None and message.model != _SYNTHETIC_MODEL and message.message_id:
        # Parallel tool uses split one response into messages that share its id and usage.
        turn.responses.setdefault(message.message_id, message)


async def _record_turn_usage(
    turn: _ClaudeTurn,
    session_model: str | None,
    owner: HelperUsageOwner | None,
    requester_id: str | None,
) -> None:
    """Count one Claude Code turn's main-conversation usage toward ``owner``'s conversation and ``requester_id``.

    The result's usage covers the turn's main conversation, including responses that sent no message, such as an
    empty reply Claude Code retried. Each message-bearing response reports its own input and cache usage when it
    starts, which splits the turn by model; the rest of the turn, and its output, which only the result reports,
    go to the model that finished it. The result's model usage is a running total that also restores earlier spend
    when a session resumes, so it is not used.
    """
    responses = list(turn.responses.values())
    finishing_model = responses[-1].model if responses else session_model
    if owner is None or finishing_model is None:
        return
    models: dict[str, TokenCounts] = {}
    for response in responses:
        models[response.model] = models.get(response.model, TokenCounts()) + _input_counts(response.usage or {})
    result_usage = (turn.result.usage if turn.result is not None else None) or {}
    # A crashed turn's result can report zeroes, so the result only ever adds to what its messages reported.
    unseen = _input_counts(result_usage) - sum(models.values(), TokenCounts())
    models[finishing_model] = models.get(finishing_model, TokenCounts()) + TokenCounts(
        input_tokens=max(unseen.input_tokens, 0),
        output_tokens=result_usage.get("output_tokens") or 0,
        cache_read_tokens=max(unseen.cache_read_tokens, 0),
        cache_write_tokens=max(unseen.cache_write_tokens, 0),
    )
    metrics = RunMetrics()
    for model, counts in models.items():
        metrics.add(MessageMetrics(tokens=counts.with_totals()), model_id=model, provider=ROUTE_PROVIDERS["anthropic"])
    if not metrics.reported:
        return
    try:
        await record_helper_usage(
            HelperUsage(run_id=uuid4().hex, model=None, provider=None, metrics=metrics),
            owner=owner,
            kind="claude_agent",
            requester_id=requester_id,
        )
    except Exception as error:
        # Claude has already done the work, so a usage write failure must not hide its reply.
        logger.warning("claude_session_usage_save_failed", error_type=type(error).__name__)


def _self_started(result: ResultMessage) -> bool:
    """Return whether Claude Code started the turn ``result`` ends on its own, such as after a background task."""
    # The CLI supplies the origin; one without a kind counts as none.
    return (result.origin or {}).get("kind") not in {None, "human"}


def _turn_text(turn: _ClaudeTurn, *, private: bool) -> str:
    """Return a turn's text or result summary, omitting raw summaries from private errors and diagnostics."""
    text = "\n".join(part for part in turn.text_parts if part).strip()
    result = turn.result
    if result is None:
        return text
    if private and result.is_error:
        return f"Claude reported an error: {text}" if text else "Claude reported an error."
    if not text and result.result and not turn.has_private_diagnostic:
        text = result.result.strip()
    return f"Claude reported an error: {text or _NO_TEXT}" if result.is_error else text


class ClaudeAgentTools(Toolkit):
    """Tools that let MindRoom agents run persistent Claude coding sessions."""

    _session_manager: ClassVar[_ClaudeSessionManager] = _ClaudeSessionManager()

    def __init__(
        self,
        api_key: str | None = None,
        anthropic_base_url: str | None = None,
        anthropic_auth_token: str | None = None,
        disable_experimental_betas: bool = False,
        cwd: str | None = None,
        model: str | None = None,
        permission_mode: str | None = _DEFAULT_PERMISSION_MODE,
        continue_conversation: bool = False,
        allowed_tools: str | None = None,
        disallowed_tools: str | None = None,
        max_turns: int | None = None,
        system_prompt: str | None = None,
        cli_path: str | None = None,
        session_ttl_minutes: int | None = _DEFAULT_SESSION_TTL_MINUTES,
        max_sessions: int | None = _DEFAULT_MAX_SESSIONS,
        *,
        agent_name: str | None = None,
        agent_state_root: Path | None = None,
        runtime_config: Config | None = None,
    ) -> None:
        self._scope: _SessionScope | None = None
        if runtime_config is not None and agent_name and agent_state_root is not None:
            try:
                agent = runtime_config.get_agent(agent_name)
            except ValueError:
                pass  # An unknown agent cannot own a session.
            else:
                self._scope = _SessionScope(agent_name, agent_state_root, agent.private is not None)
        self.api_key = api_key
        self.anthropic_base_url = anthropic_base_url
        self.anthropic_auth_token = anthropic_auth_token
        self.disable_experimental_betas = disable_experimental_betas
        self.cwd = cwd
        self.model = model
        self.permission_mode = _normalize_permission_mode(permission_mode)
        self.continue_conversation = continue_conversation and self._scope is not None and not self._scope.is_private
        self.allowed_tools = allowed_tools
        self.disallowed_tools = disallowed_tools
        self.max_turns = max(1, max_turns) if max_turns is not None else None
        self.system_prompt = system_prompt
        self.cli_path = cli_path
        self.session_ttl_minutes = _parse_int(
            session_ttl_minutes,
            default=_DEFAULT_SESSION_TTL_MINUTES,
            minimum=1,
        )
        self.max_sessions = _parse_int(max_sessions, default=_DEFAULT_MAX_SESSIONS, minimum=1)

        super().__init__(
            name="claude_agent",
            tools=[
                self.claude_agent_read,
                self.claude_agent_write,
            ],
        )

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Omit unused meta-schema fields on the instant in-memory session status lookup."""
        if function.name == "claude_agent_read":
            return replace(function, offer_background_after=False, offer_output_path=False)
        return function

    def _build_options(
        self,
        stderr_callback: typing.Callable[[str], None] | None = None,
        *,
        model: str | None = None,
        resume: str | None = None,
        fork_session: bool = False,
    ) -> ClaudeAgentOptions:
        env: dict[str, str] = {}
        if self.api_key:
            env["ANTHROPIC_API_KEY"] = self.api_key
        if self.anthropic_base_url:
            env["ANTHROPIC_BASE_URL"] = self.anthropic_base_url
        if self.anthropic_auth_token:
            env["ANTHROPIC_AUTH_TOKEN"] = self.anthropic_auth_token
        if self.disable_experimental_betas:
            env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] = "1"

        # Echo each prompt inside the turn that uses it, which tells that turn apart from ones Claude Code starts.
        extra_args = {"replay-user-messages": None}
        if self._scope is not None and self._scope.is_private:
            extra_args["no-session-persistence"] = None
        return ClaudeAgentOptions(
            cwd=self.cwd,
            model=model,
            permission_mode=self.permission_mode,
            continue_conversation=self.continue_conversation,
            resume=resume,
            fork_session=fork_session,
            allowed_tools=_parse_csv_list(self.allowed_tools),
            disallowed_tools=_parse_csv_list(self.disallowed_tools),
            max_turns=self.max_turns,
            system_prompt=self.system_prompt,
            cli_path=self.cli_path,
            env=env,
            stderr=stderr_callback,
            extra_args=extra_args,
        )

    @staticmethod
    def _build_stderr_callback(
        target: collections.deque[str],
    ) -> typing.Callable[[str], None]:
        def _on_stderr(line: str) -> None:
            cleaned = line.strip()
            if cleaned:
                target.append(cleaned)

        return _on_stderr

    def _format_session_error(
        self,
        message: str,
        error: Exception,
        *,
        model: str | None,
        resume: str | None,
        fork_session: bool,
        stderr_lines: collections.deque[str],
    ) -> str:
        if self._scope is not None and self._scope.is_private:
            # SDK errors and stderr can include paths, Claude session IDs, and raw transcript data.
            logger.warning("private_claude_session_error", error_type=type(error).__name__)
            return f"{message} check the Claude CLI and gateway configuration."
        details = [
            "Session context:",
            f"- model: {model or '(sdk default)'}",
            f"- continue_conversation: {self.continue_conversation}",
            f"- resume: {'requested' if resume else '(none)'}",
            f"- fork_session: {fork_session}",
        ]
        if resume:
            details.append("- note: `resume` must exist for the selected working-directory conversation context.")
        if stderr_lines:
            details.append("Recent Claude CLI stderr:")
            details.extend(f"- {line}" for line in list(stderr_lines)[-5:])
        return "\n".join([f"{message} {error}", *details])

    def _session_key(self, *, session_label: str | None) -> _SessionKey | None:
        call = current_call()
        if self._scope is None or call is None:
            return None
        key = _SessionKey(self._scope, call.session_id, (session_label or "").strip())
        return key if key.conversation_id else None

    def _resolve_model(self) -> str | None:
        if self.model and self.model.strip():
            return self.model.strip()
        # Without a configured model, each turn runs on the reply's own model, such as an over-budget fallback.
        context = get_tool_runtime_context()
        if context is None or context.active_model_name is None:
            return None
        model_config = context.current_config.models.get(context.active_model_name)
        if model_config is None or not model_config.id.strip():
            return None
        return model_config.id.strip()

    async def _get_or_create_session(
        self,
        *,
        session_label: str | None,
        resume: str | None,
        fork_session: bool,
    ) -> tuple[_ClaudeSessionState, bool, str | None] | str:
        """Return the session, whether it was created, and the desired model; or an error."""
        session_key = self._session_key(session_label=session_label)
        if session_key is None:
            return _NO_SCOPE
        if session_key.scope.is_private and (resume is not None or fork_session):
            return "Claude disk continuation (resume and fork_session) is unavailable for private agents."
        normalized_resume = resume.strip() if resume is not None else None
        if fork_session and not normalized_resume:
            return "Invalid session options: `fork_session` requires a non-empty `resume` session ID."

        resolved_model = self._resolve_model()
        stderr_lines: collections.deque[str] = collections.deque(maxlen=_MAX_STDERR_LINES)

        try:
            options = self._build_options(
                self._build_stderr_callback(stderr_lines),
                model=resolved_model,
                resume=normalized_resume,
                fork_session=fork_session,
            )
            policy = context.config.ai_policy if (context := get_tool_runtime_context()) is not None else None
            tags = sorted(policy.tool_tags.get("claude_agent", ())) if policy is not None else []
            # Under policy, only the configured model is part of the destination; the reply's model can change in place.
            configured_model = (self.model or "").strip() if policy is not None else ""
            fingerprint = sha256(repr((options.env, configured_model, tags)).encode()).hexdigest()
            session, created = await self._session_manager.get_or_create(
                session_key,
                options,
                fingerprint,
                ttl_seconds=self.session_ttl_minutes * 60,
                max_sessions=self.max_sessions,
            )
            if created:
                session.stderr_lines = stderr_lines
            elif normalized_resume or fork_session:
                return (
                    "The Claude session already exists; runtime `resume`/`fork_session` apply only when creating "
                    'a new session. Use a different `session_label` or call `claude_agent_write(action="end")` first.'
                )
        except Exception as exc:
            return self._format_session_error(
                "Failed to start Claude session:",
                exc,
                model=resolved_model,
                resume=normalized_resume,
                fork_session=fork_session,
                stderr_lines=stderr_lines,
            )
        return session, created, resolved_model

    async def claude_agent_write(
        self,
        action: _WriteAction,
        prompt: str | None = None,
        session_label: str | None = None,
        resume: str | None = None,
        fork_session: bool | None = None,
    ) -> str:
        """Start, message, interrupt, or close a persistent Claude coding session.

        - `start`: start or reuse session (`resume`/`fork_session` apply on creation only).
        - `send`: send `prompt` and return response (creates session if needed).
        - `interrupt`: interrupt active session.
        - `end`: close active session.

        Args:
            action: Action.
            prompt: Prompt text (send).
            session_label: Optional label.
            resume: Claude session ID to resume (start, send).
            fork_session: Fork resumed session (start, send).

        """
        params: dict[str, object] = {
            "prompt": prompt,
            "session_label": session_label,
            "resume": resume,
            "fork_session": fork_session,
        }
        if (error := validate_action_params("claude_agent_write", action, _WRITE_ALLOWED, params)) is not None:
            return error
        if action == "start":
            result = await self._get_or_create_session(
                session_label=session_label,
                resume=resume,
                fork_session=False if fork_session is None else fork_session,
            )
            if isinstance(result, str):
                return result
            return "Started Claude session." if result[1] else "Reusing Claude session."
        if action == "send":
            return await self._send_prompt(
                prompt,
                session_label=session_label,
                resume=resume,
                fork_session=False if fork_session is None else fork_session,
            )
        if action == "interrupt":
            return await self._interrupt_session(session_label=session_label)
        return await self._end_session(session_label=session_label)

    async def _send_prompt(
        self,
        prompt: str | None,
        *,
        session_label: str | None = None,
        resume: str | None = None,
        fork_session: bool = False,
    ) -> str:
        trimmed_prompt = prompt.strip() if isinstance(prompt, str) else ""
        if not trimmed_prompt:
            return "Prompt is required."

        acquire_result = await self._get_or_create_session(
            session_label=session_label,
            resume=resume,
            fork_session=fork_session,
        )
        if isinstance(acquire_result, str):
            return acquire_result
        session, _created, resolved_model = acquire_result

        normalized_resume = resume.strip() if resume is not None else None
        session_error: str | None = None
        async with session.lock:
            session.last_used_at = monotonic()
            session.usage_owner = get_helper_usage_owner()
            session.requester_id = current_requester_id()
            try:
                if session.model != resolved_model:
                    # A reused session runs each turn on that reply's model, such as an over-budget fallback.
                    await session.process.client.set_model(resolved_model)
                    session.model = resolved_model
                prompt_id = str(uuid4())
                await session.process.client.query(user_message(trimmed_prompt, uuid=prompt_id))
                response = await self._collect_response(session, prompt_id)
            except Exception as exc:
                # Any failure leaves the session unusable, such as a control request Claude Code never answered.
                session_error = self._format_session_error(
                    "Claude session error:",
                    exc,
                    model=resolved_model,
                    resume=normalized_resume,
                    fork_session=fork_session,
                    stderr_lines=session.stderr_lines,
                )
            finally:
                # The session is idle from the end of the call, however it ends, such as a stopped one.
                session.last_used_at = monotonic()

        if session_error is not None:
            await self._session_manager.close_session(session)
            return session_error

        return response

    async def _collect_response(  # noqa: C901
        self,
        session: _ClaudeSessionState,
        prompt_id: str,
    ) -> str:
        """Read Claude Code's turns through the one that answers the prompt sent as ``prompt_id``, and return the reply.

        Results of turns Claude Code started on its own, such as after a background task, are read past unless the
        prompt joined that turn, which its echo shows, or Claude Code dropped a prompt there. Turns read before the
        answer stay in the reply, and each turn counts toward this call's requester as soon as it ends. A stopped
        call's unread answer, unless it came in a turn Claude Code started itself, ends the next call's read instead.
        """
        tool_names: list[str] = []
        turns = [_ClaudeTurn()]
        answered = False

        while True:
            message = await session.process.messages.get()
            if isinstance(message, Exception):
                # The stream has ended, so a call already waiting for this session reads the same error.
                session.process.messages.put_nowait(message)
                raise message
            turn = turns[-1]
            if isinstance(message, UserMessage):
                answered = answered or message.uuid == prompt_id
            elif isinstance(message, SystemMessage) and message.data.get("prevent_continuation"):
                # Claude Code dropped a prompt without running it, such as one a hook blocked, and says why.
                reason = message.data.get("content")
                if isinstance(reason, str) and reason:
                    turn.text_parts.append(reason)
                answered = True
            elif isinstance(message, AssistantMessage):
                _add_response(turn, message)
                private_diagnostic = session.key.scope.is_private and message.error is not None
                turn.has_private_diagnostic |= private_diagnostic
                for block in message.content:
                    if isinstance(block, TextBlock) and block.text and not private_diagnostic:
                        turn.text_parts.append(block.text)
                    elif isinstance(block, ToolUseBlock):
                        tool_names.append(block.name)
            elif isinstance(message, ResultMessage):
                turn.result = message
                if not session.key.scope.is_private:
                    session.claude_session_id = message.session_id
                await _record_turn_usage(turn, session.model, session.usage_owner, session.requester_id)
                if answered or not _self_started(message):
                    parts = (_turn_text(item, private=session.key.scope.is_private) for item in turns)
                    text = "\n".join(filter(None, parts)) or _NO_TEXT
                    return self._format_response_output(text, tool_names, message)
                turns.append(_ClaudeTurn())

    def _format_response_output(
        self,
        response_text: str,
        tool_names: list[str],
        result: ResultMessage,
    ) -> str:
        lines = [response_text]
        if result.total_cost_usd is not None:
            lines.append(f"[Claude session cost: ${result.total_cost_usd:.4f}]")
        if tool_names:
            unique_tools = ", ".join(sorted(set(tool_names)))
            lines.append(f"[Claude tools used: {unique_tools}]")
        return "\n\n".join(line for line in lines if line)

    async def claude_agent_read(
        self,
        session_label: str | None = None,
    ) -> str:
        """Show age, idle time, and Claude session ID for the current persistent Claude session."""
        session_key = self._session_key(session_label=session_label)
        if session_key is None:
            return _NO_SCOPE
        session = await self._session_manager.get(session_key)
        if session is None:
            return _NO_SESSION

        now = monotonic()
        age_seconds = int(now - session.created_at)
        idle_seconds = int(now - session.last_used_at)
        status = f"Claude session is active.\n- age: {age_seconds}s\n- idle: {idle_seconds}s"
        if not session_key.scope.is_private:
            status += f"\n- claude_session_id: {session.claude_session_id or '(not available yet)'}"
        return status

    async def _interrupt_session(
        self,
        *,
        session_label: str | None = None,
    ) -> str:
        session_key = self._session_key(session_label=session_label)
        if session_key is None:
            return _NO_SCOPE
        session = await self._session_manager.get(session_key)
        if session is None:
            return _NO_SESSION

        try:
            await session.process.client.interrupt()
            session.last_used_at = monotonic()
        except ClaudeSDKError as exc:
            if session_key.scope.is_private:
                return "Failed to interrupt Claude session."
            return f"Failed to interrupt Claude session: {exc}"
        return "Interrupt sent to Claude session."

    async def _end_session(
        self,
        *,
        session_label: str | None = None,
    ) -> str:
        session_key = self._session_key(session_label=session_label)
        if session_key is None:
            return _NO_SCOPE
        removed = await self._session_manager.close(session_key)
        if not removed:
            return _NO_SESSION
        return "Closed Claude session."


# The runtime's orderly shutdown closes the sessions, which counts the turns no call read, such as a stopped call's answer.
close_at_process_shutdown(lambda: ClaudeAgentTools._session_manager.close_all())

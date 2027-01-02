"""Start and verify isolated Claude Code processes."""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import stat
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass, field
from functools import cache, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKError,
    CLINotFoundError,
    RateLimitEvent,
    SystemMessage,
    ToolResultBlock,
    UserMessage,
)

from mindroom import __version__
from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.constants import CLAUDE_CODE_PARKED_TTL_SECONDS
from mindroom.llm.errors import AuthenticationFailed, ModelStageError, ProviderError, ProviderUnavailable
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root
from mindroom.providers.claude_code.bridge import ToolBridge, tool_names
from mindroom.providers.claude_code.launcher import CLI_ENV, KEEP_ENV
from mindroom.providers.claude_code.tool_naming import SERVER_NAME, TOOL_PREFIX
from mindroom.providers.claude_sdk_process import ClaudeProcess, user_message
from mindroom.providers.live_sessions import SWEEP_INTERVAL_SECONDS, LiveProcess, SessionRegistry
from mindroom.usage.limit_store import record_claude_rate_limit

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from claude_agent_sdk import ClaudeSDKClient, RateLimitInfo

    from mindroom.llm.provider import ToolSpec
    from mindroom.providers.claude_code.settings import ClaudeCodeTarget
    from mindroom.providers.session_prompt import Answer

__all__ = ["SESSIONS", "LiveSession", "require_profile"]

logger = get_logger(__name__)

# The oldest binary this route was run against; before 2.1.295 the model could reach tools beyond ``--tools``.
_MIN_VERSION = (2, 1, 328)
# How long Claude Code may take to say that it is ready, with MindRoom's tool server connected.
_READY_SECONDS = 30.0
# A replay echo can hold the whole Messages API input (up to 128 MB, including base64), plus its JSON envelope.
_MAX_MESSAGE_BYTES = 160 * 1024 * 1024
# Claude Code features that would duplicate MindRoom's or hide its tools: memory files, compaction, and tool search.
_ISOLATION_ENV = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    "DISABLE_AUTO_COMPACT": "1",
    "ENABLE_TOOL_SEARCH": "false",
    # Otherwise each new process sends the whole conversation to a small model to name a terminal nobody sees.
    "CLAUDE_CODE_DISABLE_TERMINAL_TITLE": "1",
    "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    # The SDK only defaults this when it did not inherit a value, so set it explicitly.
    "CLAUDE_CODE_SDK_READS_SESSION_STATE": "1",
    # Give the SDK and CLI the default explicitly so the SDK need not read the parent environment.
    "CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS": "600000",
    # A call that waits long is not moved to the background, where the model would go on without its result.
    "CLAUDE_CODE_DISABLE_MCP_TASK_BACKGROUND": "1",
    "CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS": "0",
    # MindRoom already bounds its tool results; Claude Code would replace a longer one with a file it cannot read.
    "MAX_MCP_OUTPUT_TOKENS": "200000",
    # A parked call waits for MindRoom's loop, such as for an approval: Claude Code must outwait the parked process.
    "MCP_TOOL_TIMEOUT": str(int((CLAUDE_CODE_PARKED_TTL_SECONDS + 10 * SWEEP_INTERVAL_SECONDS) * 1000)),
}
# The SDK reads these in the parent during connect, with no options override.
_SDK_PARENT_ENV = {"CLAUDE_AGENT_SDK_SKIP_VERSION_CHECK", "CLAUDE_CODE_STREAM_CLOSE_TIMEOUT"}
# How Claude Code names the plans of a Claude subscription; an account without one is "Claude API".
_PLAN = re.compile(r"Claude (Pro|Team|Enterprise|(?:Max|Ultra)( \d+x)?)")
_NOT_FOUND = (
    "Claude Code was not found. Install it (https://claude.com/claude-code), run `claude auth login` as the user "
    "that runs MindRoom, and set `extra_kwargs.cli_path` if `claude` is not on MindRoom's PATH."
)
_OTHER_TOOLS = "Claude Code did not connect exactly MindRoom's tools, so it got no request."


@dataclass(eq=False, slots=True)
class LiveSession(LiveProcess):
    """One Claude Code process and what it last answered with.

    ``inventoried`` says the turn it runs started with exactly MindRoom's tools, before which none of its output
    counts. ``counted`` sums the usage its model messages reported in that turn, ``ledger`` what Claude Code said the
    process had used by the end of its last turn, and ``rejected`` is the plan limit it last reported.
    """

    process: ClaudeProcess
    bridge: ToolBridge
    provider: str
    target: ClaudeCodeTarget
    inventoried: bool = False
    counted: dict[str, int] = field(default_factory=dict)
    ledger: dict[str, int] = field(default_factory=dict)
    rejected: RateLimitInfo | None = None
    answer: Answer | None = None
    user_echo: str | None = None

    async def close(self) -> None:
        """Stop the CLI and disconnect its tool bridge."""
        await self.process.close()

    def record_rate_limit(self, info: RateLimitInfo) -> None:
        """Store the latest plan limit on this session and record it in the passive limit store."""
        self.rejected = info
        utilization = 1.0 if info.utilization is None and info.status == "rejected" else info.utilization
        with suppress(Exception):
            record_claude_rate_limit(
                self.target.scope_key,
                rate_limit_type=info.rate_limit_type,
                utilization=utilization,
                resets_at=info.resets_at,
            )

    def broken(self) -> str | None:
        """Return why the resting process cannot be continued: its tool server failed, or it did not rest."""
        bridge = self.bridge
        messages = self.process.messages
        while bridge.failure is None and not messages.empty():
            message = messages.get_nowait()
            if isinstance(message, RateLimitEvent):
                self.record_rate_limit(message.rate_limit_info)
            elif isinstance(message, UserMessage) and self.accept_user_echo(message):
                continue
            elif isinstance(message, UserMessage) and (refused := _ignored_refusal(message, bridge)) is not None:
                bridge.ignored -= refused
            elif not isinstance(message, SystemMessage):
                bridge.failure = f"Claude Code did not wait for MindRoom ({type(message).__name__})"
        if bridge.failure is None and not all(call.made.done() for call in bridge.calls.values()):
            bridge.failure = "Claude Code made a tool call the model did not write"
        return bridge.failure

    async def send(self, blocks: list[dict[str, Any]]) -> None:
        """Send one user message, which starts a turn."""
        self.inventoried, self.counted = False, {}
        self.bridge.ignored.clear()
        await self._write_user(blocks)

    async def resume(self, results: dict[str, dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
        """Continue a turn, writing any directive before results can release the waiting model."""
        if not results:
            await self.send(blocks)
        else:
            if blocks:
                await self._write_user(blocks)
            self.bridge.resolve(results)

    def accept_user_echo(self, message: UserMessage) -> bool:
        """Recognize the replay of the user message written by this session."""
        if self.user_echo is None or message.uuid != self.user_echo or message.parent_tool_use_id is not None:
            return False
        self.user_echo = None
        return True

    async def _write_user(self, blocks: list[dict[str, Any]]) -> None:
        """Write new user input without resetting the state of a turn waiting on tools."""
        self.user_echo = str(uuid4())
        try:
            await self.process.client.query(user_message(blocks, uuid=self.user_echo))
        except ClaudeSDKError as error:
            msg = f"Claude Code stopped: {self.target.redact(str(error))}"
            raise ProviderUnavailable(msg, provider=self.provider) from (None if self.target.profile else error)


def _ignored_refusal(message: UserMessage, bridge: ToolBridge) -> set[str] | None:
    """Return the ignored call ids refused by ``message``, or None if it carries anything else."""
    if not isinstance(message.content, list) or not message.content:
        return None
    ids = {
        block.tool_use_id
        for block in message.content
        if isinstance(block, ToolResultBlock)
        and block.is_error is True
        and block.tool_use_id in bridge.ignored
        and block.tool_use_id not in bridge.calls
        and block.tool_use_id not in bridge.unconfirmed
    }
    return ids if len(ids) == len(message.content) else None


def _startup_error(info: dict[str, Any] | None, provider: str, target: ClaudeCodeTarget) -> AuthenticationFailed | None:
    """Return why the Claude Code that answered with ``info`` at start-up must not get a prompt, or None.

    Only a binary that sends prompts verbatim, signed in to a plan of a Claude subscription and nothing else, passes.
    """
    info = info or {}
    version = str(info.get("claude_code_version") or "unknown")
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    account = info.get("account") or {}
    other = account.get("apiKeySource") or account.get("tokenSource")
    if match is None or tuple(map(int, match.groups())) < _MIN_VERSION:
        minimum = ".".join(map(str, _MIN_VERSION))
        message = (
            f"Claude Code {target.redact(version)} is too old; {minimum} or later is required. Run `claude update`."
        )
    elif other == "none":
        message = f"Claude Code is not signed in. {target.sign_in_hint}"
    elif other not in (None, "claude.ai"):
        message = (
            f"Claude Code would use a credential from {target.redact(str(other))} instead of your Claude sign-in. "
            "Remove it. "
            f"{target.sign_in_hint} To pay with a key, use `provider: anthropic`."
        )
    elif account.get("apiProvider") != "firstParty" or not _PLAN.fullmatch(str(account.get("subscriptionType"))):
        message = f"Claude Code is not signed in to a Claude subscription. {target.sign_in_hint}"
    else:
        return None
    return AuthenticationFailed(message, provider=provider, status_code=401)


async def _refuse_unless_ready(
    client: ClaudeSDKClient,
    bridge: ToolBridge,
    provider: str,
    target: ClaudeCodeTarget,
) -> None:
    """Raise unless Claude Code may get a prompt: signed in to a subscription, with exactly the tools MindRoom offers.

    Its tool server connects a moment after it starts, so that is awaited.
    """
    info = await client.get_server_info()
    # The rest of what Claude Code says at start-up names the account, which is never logged.
    version = str((info or {}).get("claude_code_version") or "unknown")
    logger.debug("claude_code_started", cli=target.redact(target.cli_path or ""), version=target.redact(version))
    if (refused := _startup_error(info, provider, target)) is not None:
        raise refused
    wanted = bridge.expected_inventory()
    while True:
        servers = (await client.get_mcp_status()).get("mcpServers")
        if not isinstance(servers, list):
            raise ProviderError(_OTHER_TOOLS, provider=provider)
        found = {
            server.get("name"): (server.get("status"), sorted(tool.get("name", "") for tool in server.get("tools", ())))
            for server in servers
        }
        if found == wanted:
            return
        if not set(found) <= set(wanted) or any(status != "pending" for status, _tools in found.values()):
            raise ProviderError(_OTHER_TOOLS, provider=provider)
        await asyncio.sleep(0.05)


def require_profile(target: ClaudeCodeTarget, provider: str) -> None:
    """Reject a missing explicit profile before starting or continuing Claude Code."""
    if not target.profile_available():
        msg = f"The configured Claude Code profile directory is missing or unavailable. {target.sign_in_hint}"
        raise AuthenticationFailed(msg, provider=provider, status_code=401)


def _prepare(root: Path, system: str, provider: str, target: ClaudeCodeTarget) -> tuple[Path, Path | None, Path]:
    """Check the launch target and prepare its launcher, empty working directory, and optional prompt file."""
    if target.cli_path is None or not Path(target.cli_path).is_file():
        raise AuthenticationFailed(_NOT_FOUND, provider=provider)
    require_profile(target, provider)
    home = root / "claude_code"
    cwd = home / "cwd"
    for directory in (home, cwd):
        if directory.is_symlink():
            msg = f"Claude Code runtime directory is a symlink: {target.redact(str(directory))}"
            raise ProviderError(msg, provider=provider)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)
    if any(cwd.iterdir()):
        msg = f"Claude Code working directory is not empty: {target.redact(str(cwd))}"
        raise ProviderError(msg, provider=provider)
    launcher = _prepare_launcher(home, provider)
    if not system:
        return cwd, None, launcher
    # A system prompt is too long for a command line.
    descriptor, path = tempfile.mkstemp(dir=home)
    prompt = Path(path)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(system)
    except BaseException:
        with suppress(OSError):
            prompt.unlink(missing_ok=True)
        raise
    return cwd, prompt, launcher


@cache
def _launcher_payload() -> bytes:
    script = Path(__file__).with_name("launcher.py")
    return f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -IS {shlex.quote(str(script))} "$@"\n'.encode()


def _prepare_launcher(home: Path, provider: str) -> Path:
    """Publish a stable executable without rewriting the file another start may be executing."""
    launcher = (home / "exec-claude").absolute()
    payload = _launcher_payload()
    if (
        not launcher.is_file(follow_symlinks=False)
        or stat.S_IMODE(launcher.lstat().st_mode) != 0o700
        or launcher.read_bytes() != payload
    ):
        with open_directory_within_root(home) as directory:
            atomic_write_bytes_at(directory, launcher.name, payload, file_mode=0o700)
    if not os.access(launcher, os.X_OK):
        msg = f"Claude Code launcher is not executable: {launcher}. Check its permissions and the storage mount."
        raise ProviderError(msg, provider=provider)
    return launcher


async def _launch(
    provider: str,
    storage_root: Path,
    target: ClaudeCodeTarget,
    system: str,
    tools: Sequence[ToolSpec],
    options: dict[str, Any],
    check_dispatch: Callable[[], None] | None,
) -> LiveSession:
    """Launch the CLI and close it if verification fails."""
    session = prompt = None
    try:
        try:
            bridge = ToolBridge(names=tool_names(tools, provider))
            cwd, prompt, launcher = await asyncio.to_thread(_prepare, storage_root, system, provider, target)
            assert target.cli_path is not None
            keep = {"CLAUDE_CODE_ENTRYPOINT", *_ISOLATION_ENV}  # Fail safe if the SDK adds other prefixed settings.
            sdk_options = ClaudeAgentOptions(
                **options,
                system_prompt={"type": "file", "path": str(prompt)} if prompt else "",
                cwd=cwd,
                tools=[],
                skills=[],
                setting_sources=[],
                strict_mcp_config=True,
                permission_mode="dontAsk",
                settings='{"disableAllHooks":true}',
                # Without it a user's ``@/path`` would make Claude Code read that file.
                verbatim_prompts=True,
                include_partial_messages=True,
                env={**_ISOLATION_ENV, **target.child_env, CLI_ENV: target.cli_path, KEEP_ENV: " ".join(sorted(keep))},
                extra_args={"no-session-persistence": None, "replay-user-messages": None},
                max_buffer_size=_MAX_MESSAGE_BYTES,
                client_app=f"mindroom/{__version__}",
                stderr=lambda line: logger.debug("claude_code_stderr", line=target.redact(line)),
            )
            sdk_options.cli_path = launcher
            if tools:
                server = bridge.server(tools)
                sdk_options.mcp_servers = {SERVER_NAME: {"type": "sdk", "name": SERVER_NAME, "instance": server}}
                sdk_options.allowed_tools = [f"{TOOL_PREFIX}*"]
            process = await ClaudeProcess.open(sdk_options, messages=bridge.messages, check_dispatch=check_dispatch)
            session = LiveSession(process, bridge, provider, target)
            async with asyncio.timeout(_READY_SECONDS):
                await _refuse_unless_ready(process.client, bridge, provider, target)
        finally:
            # Claude Code read the prompt when it started.
            if prompt is not None:
                await asyncio.to_thread(prompt.unlink, missing_ok=True)
    except BaseException as error:
        if session is not None:
            await session.close()
        if isinstance(error, CLINotFoundError):
            raise AuthenticationFailed(_NOT_FOUND, provider=provider) from (None if target.profile else error)
        # The SDK raises a plain exception for a request about its state that Claude Code rejects.
        if isinstance(error, Exception) and not isinstance(error, (ModelStageError, ProviderError)):
            msg = f"Claude Code did not start: {target.redact(str(error) or type(error).__name__)}"
            raise ProviderUnavailable(msg, provider=provider) from (None if target.profile else error)
        raise
    return session


class _ClaudeSessions(SessionRegistry[LiveSession]):
    async def start(
        self,
        *,
        provider: str,
        storage_root: Path,
        target: ClaudeCodeTarget,
        system: str = "",
        tools: Sequence[ToolSpec] = (),
        replaces: LiveSession | None = None,
        check_dispatch: Callable[[], None] | None = None,
        **options: Any,  # noqa: ANN401 - fields of ``ClaudeAgentOptions``
    ) -> LiveSession:
        """Start and verify a process, reusing its predecessor's slot when replacing it."""
        if names := sorted(_SDK_PARENT_ENV.intersection(os.environ)):
            msg = f"Unset {', '.join(names)} in MindRoom's environment. The Claude Agent SDK reads these directly."
            raise AuthenticationFailed(msg, provider=provider)
        session = await self.open(
            provider,
            partial(_launch, provider, storage_root, target, system, tools, options, check_dispatch),
            storage_root=storage_root,
            replaces=replaces,
        )
        assert session is not None
        return session


SESSIONS = _ClaudeSessions("claude_code", "Claude Code", parked_ttl_seconds=CLAUDE_CODE_PARKED_TTL_SECONDS)

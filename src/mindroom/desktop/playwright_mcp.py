"""Playwright MCP extension adapter for the Matrix desktop bridge."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from mcp import StdioServerParameters
from mcp.client.stdio import get_default_environment
from mcp.types import ImageContent, TextContent

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mcp.types import CallToolResult

from mindroom.browser.playwright_mcp_session import PLAYWRIGHT_MCP_PACKAGE, PlaywrightMCPSession

MAX_RESULT_CHARS = 32_000
MAX_RESULT_JSON_BYTES = 24_000
MAX_IMAGE_BYTES = 10 * 1024 * 1024
_TRUNCATION_SUFFIX = "\n…"
_OBSERVE_ACTIONS = frozenset({"status", "profiles", "tabs", "snapshot", "screenshot", "console"})
STABLE_BROWSER_CONTROL_ACTIONS = (
    "start",
    "stop",
    "open",
    "focus",
    "close",
    "navigate",
    "pdf",
    "upload",
    "dialog",
    "act",
)
_CONTROL_ACTIONS = frozenset(STABLE_BROWSER_CONTROL_ACTIONS)
_SUPPORTED_CONTROL_ACTIONS = ("start", "stop", "open")
_UNBOUND_PAGE_ACTIONS = _CONTROL_ACTIONS - frozenset(_SUPPORTED_CONTROL_ACTIONS)
ALL_BROWSER_ACTIONS = _OBSERVE_ACTIONS | _CONTROL_ACTIONS
# The actions the extension serves; the rest need stable page identity, which Playwright MCP does not expose.
SUPPORTED_BROWSER_ACTIONS = _OBSERVE_ACTIONS | frozenset(_SUPPORTED_CONTROL_ACTIONS)


class PlaywrightBrowserError(RuntimeError):
    """The local Playwright MCP browser provider could not complete a request."""


class PlaywrightActionOutcomeUnknownError(PlaywrightBrowserError):
    """A browser control call failed after dispatch and may have changed page state."""


@dataclass(frozen=True, slots=True)
class BrowserImage:
    """One image returned by a browser MCP tool call."""

    content: bytes
    mime_type: str


@dataclass(frozen=True, slots=True)
class BrowserProviderResult:
    """Bounded browser result ready for a Matrix response."""

    payload: dict[str, object]
    image: BrowserImage | None = None


class BrowserProvider(Protocol):
    """Async browser capability hosted beside the local desktop bridge."""

    async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
        """Execute one validated browser action."""
        ...

    async def close(self) -> None:
        """Close local browser-provider resources."""
        ...


@dataclass(frozen=True, slots=True)
class _MCPCall:
    tool_name: str
    arguments: dict[str, object]


@dataclass(frozen=True, slots=True)
class _ScreenshotOutput:
    path: Path
    mime_type: str


class PlaywrightMCPBrowserProvider:
    """Own extension launch policy, action restrictions, and browser result handling.

    Each shared session owns its MCP transport and subprocesses. User-facing
    stop retires that session before a later start creates a fresh one; close
    permanently forbids restart. Screenshot files are removed after the shared
    session settles each call, including cancellation and late process output.

    Observations never create a session. That check and session selection run
    together under the actor lock, so a local stop that overlaps a remote
    observation leaves the extension disconnected.
    """

    def __init__(
        self,
        *,
        output_dir: Path,
        executable_path: Path | None = None,
        user_data_dir: Path | None = None,
        command: str = "npx",
        package: str = PLAYWRIGHT_MCP_PACKAGE,
        call_timeout_seconds: float = 90.0,
        extension_token: str | None = None,
    ) -> None:
        if isinstance(call_timeout_seconds, bool) or not 1 <= call_timeout_seconds <= 120:
            msg = "Playwright MCP call timeout must be between 1 and 120 seconds."
            raise ValueError(msg)
        if not package.strip():
            msg = "Playwright MCP package must not be empty."
            raise ValueError(msg)
        if extension_token is not None and not extension_token.strip():
            msg = "Playwright MCP extension token must not be empty when provided."
            raise ValueError(msg)
        self._output_dir = output_dir.expanduser().resolve()
        self._executable_path = executable_path.expanduser().resolve() if executable_path is not None else None
        self._user_data_dir = user_data_dir.expanduser().resolve() if user_data_dir is not None else None
        self._command = command
        self._package = package
        self._call_timeout_seconds = float(call_timeout_seconds)
        self._extension_token = extension_token
        self._session: PlaywrightMCPSession | None = None
        self._actor_lock = asyncio.Lock()
        self._closed = False

    async def execute(self, action: str, parameters: dict[str, object]) -> BrowserProviderResult:
        """Translate the stable MindRoom browser surface into Playwright MCP calls."""
        if action not in ALL_BROWSER_ACTIONS:
            msg = f"Unsupported Playwright browser action: {action}."
            raise PlaywrightBrowserError(msg)
        if action == "profiles":
            reject_unexpected_browser_params(parameters, frozenset())
            return BrowserProviderResult(
                {
                    **_browser_capabilities(),
                    "action": action,
                    "profiles": ["extension"],
                    "provider": "playwright_mcp_extension",
                    "selected_profile": "extension",
                    "status": "ok",
                },
            )
        if action == "stop" or (action == "status" and not self.running):
            reject_unexpected_browser_params(parameters, frozenset())
            if action == "stop":
                await self._stop_actor(permanent=False)
            return BrowserProviderResult(
                {
                    **_browser_capabilities(),
                    "action": action,
                    "provider": "playwright_mcp_extension",
                    "running": False,
                    "status": "ok",
                },
            )

        call, screenshot_output = self._call_with_screenshot_output(action, parameters)
        try:
            result = await self._call_tool(
                call.tool_name,
                call.arguments,
                may_start=browser_action_requires_control(action),
            )
            provider_result = _provider_result(action, result, max_chars=_result_max_chars(parameters))
            if screenshot_output is None:
                return provider_result
            return BrowserProviderResult(
                payload=provider_result.payload,
                image=_browser_image_file(screenshot_output.path, screenshot_output.mime_type),
            )
        except PlaywrightBrowserError as exc:
            if browser_action_requires_control(action):
                raise PlaywrightActionOutcomeUnknownError(str(exc)) from exc
            raise
        finally:
            if screenshot_output is not None:
                screenshot_output.path.unlink(missing_ok=True)

    @property
    def mode(self) -> str:
        """Return this provider's browser connection mode."""
        return "extension"

    @property
    def stable_targeting(self) -> bool:
        """Return whether this provider binds actions to immutable page handles."""
        return False

    def capabilities(self) -> dict[str, object]:
        """Report extension-mode capabilities for desktop status responses."""
        return {
            "mode": self.mode,
            **_browser_capabilities(),
            "running": self.running,
        }

    @property
    def running(self) -> bool:
        """Return whether the local MCP actor is alive."""
        return self._session is not None and self._session.running

    async def close(self) -> None:
        """Permanently close the provider and all owned transport resources."""
        await self._stop_actor(permanent=True)

    async def _stop_actor(self, *, permanent: bool) -> None:
        async with self._actor_lock:
            if permanent:
                self._closed = True
            session = self._session
            if session is not None:
                await session.close()
                self._session = None

    async def _call_tool(self, tool_name: str, arguments: dict[str, object], *, may_start: bool) -> CallToolResult:
        async with self._actor_lock:
            if self._closed:
                msg = "Playwright browser provider is closed."
                raise PlaywrightBrowserError(msg)
            if self._session is None or not self._session.running:
                if not may_start:
                    msg = (
                        "Playwright browser observation requires an active local connection. "
                        "Run browser_control(action='start', target='desktop') while the desktop control lease is active."
                    )
                    raise PlaywrightBrowserError(msg)
                self._session = self._new_session()
            session = self._session
        try:
            return await session.call_tool(tool_name, arguments)
        except TimeoutError as exc:
            msg = f"Playwright MCP tool {tool_name} did not answer within {self._call_timeout_seconds:g} seconds."
            raise PlaywrightBrowserError(msg) from exc
        except Exception as exc:
            raise _browser_error(tool_name, exc) from exc

    def _new_session(self) -> PlaywrightMCPSession:
        if shutil.which(self._command) is None:
            msg = f"Playwright browser support requires '{self._command}' on the local computer."
            raise PlaywrightBrowserError(msg)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._output_dir.chmod(0o700)
        return PlaywrightMCPSession(
            StdioServerParameters(
                command=self._command,
                args=self._server_args(),
                env=self._server_environment(),
                cwd=str(self._output_dir),
            ),
            call_timeout_seconds=self._call_timeout_seconds,
            cancelled_call_cleanup=self._remove_cancelled_call_screenshot,
        )

    def _remove_cancelled_call_screenshot(self, tool_name: str, arguments: dict[str, object]) -> None:
        """Remove late output only after the abandoned MCP call has stopped."""
        if tool_name != "browser_take_screenshot":
            return
        filename = arguments.get("filename")
        if not isinstance(filename, str) or Path(filename).name != filename:
            return
        path = (self._output_dir / filename).resolve()
        if path.parent == self._output_dir:
            path.unlink(missing_ok=True)

    def _server_args(self) -> list[str]:
        args = [
            "--yes",
            self._package,
            "--extension",
            "--caps",
            "vision",
            "--output-dir",
            str(self._output_dir),
            "--output-mode",
            "stdout",
        ]
        if self._executable_path is not None:
            args.extend(["--executable-path", str(self._executable_path)])
        return args

    def _server_environment(self) -> dict[str, str]:
        environment = get_default_environment()
        if self._user_data_dir is not None:
            environment["PWTEST_EXTENSION_USER_DATA_DIR"] = str(self._user_data_dir)
        if self._extension_token is not None:
            environment["PLAYWRIGHT_MCP_EXTENSION_TOKEN"] = self._extension_token
        return environment

    def _call_with_screenshot_output(
        self,
        action: str,
        parameters: dict[str, object],
    ) -> tuple[_MCPCall, _ScreenshotOutput | None]:
        call = _mcp_call(action, parameters)
        if action != "screenshot":
            return call, None
        image_type = optional_browser_str(parameters, "type") or "png"
        path = self._output_dir / f"mindroom-screenshot-{uuid4().hex}.{image_type}"
        screenshot_call = _MCPCall(call.tool_name, {**call.arguments, "filename": path.name})
        return screenshot_call, _ScreenshotOutput(path=path, mime_type=f"image/{image_type}")


def browser_action_requires_control(action: str) -> bool:
    """Return whether one browser action mutates browser or page state."""
    if action not in ALL_BROWSER_ACTIONS:
        msg = f"Unsupported Playwright browser action: {action}."
        raise PlaywrightBrowserError(msg)
    return action in _CONTROL_ACTIONS


def _mcp_call(  # noqa: C901
    action: str,
    parameters: dict[str, object],
) -> _MCPCall:
    if parameters.get("targetId") is not None:
        msg = (
            "Playwright extension targetId is unsupported because MCP tab indices can change; "
            "stable page identity is unavailable. Only observation, start, stop, and open are supported."
        )
        raise PlaywrightBrowserError(msg)
    if action in _UNBOUND_PAGE_ACTIONS:
        msg = (
            f"Playwright extension cannot execute {action}: stable page identity is unavailable. "
            "Existing-page control requires upstream stable targeting; reconnecting, reselecting, "
            "or refreshing a snapshot cannot make it safe. Use the host browser for page control, "
            "or select this browser through local desktop controls. "
            "Supported extension control actions: start, stop, open."
        )
        raise PlaywrightBrowserError(msg)
    if action in {"start", "status", "tabs"}:
        reject_unexpected_browser_params(parameters, frozenset())
        return _MCPCall("browser_tabs", {"action": "list"})
    if action == "open":
        reject_unexpected_browser_params(parameters, frozenset({"targetUrl"}))
        return _MCPCall("browser_tabs", {"action": "new", "url": required_browser_str(parameters, "targetUrl")})
    if action == "snapshot":
        allowed = frozenset({"selector", "depth", "maxChars"})
        reject_unexpected_browser_params(parameters, allowed)
        arguments: dict[str, object] = {}
        selector = optional_browser_str(parameters, "selector")
        if selector is not None:
            arguments["target"] = selector
        depth = optional_browser_positive_int(parameters, "depth")
        if depth is not None:
            arguments["depth"] = depth
        return _MCPCall("browser_snapshot", arguments)
    if action == "screenshot":
        allowed = frozenset({"fullPage", "ref", "element", "type"})
        reject_unexpected_browser_params(parameters, allowed)
        target = optional_browser_str(parameters, "ref") or optional_browser_str(parameters, "element")
        arguments: dict[str, object] = {
            "type": optional_browser_str(parameters, "type") or "png",
            "scale": "css",
            "fullPage": bool(parameters.get("fullPage", False)),
        }
        if target is not None:
            arguments.update({"element": target, "target": target})
        return _MCPCall("browser_take_screenshot", arguments)
    if action == "console":
        reject_unexpected_browser_params(parameters, frozenset({"level"}))
        level = optional_browser_str(parameters, "level") or "info"
        return _MCPCall("browser_console_messages", {"level": level})
    msg = f"Unsupported Playwright browser action: {action}."
    raise PlaywrightBrowserError(msg)


def _browser_capabilities() -> dict[str, object]:
    """Report the extension's supported control contract without inventing target IDs."""
    return {
        "stable_targeting": False,
        "supported_control_actions": list(_SUPPORTED_CONTROL_ACTIONS),
    }


def browser_provider_capabilities(provider: BrowserProvider) -> dict[str, object]:
    """Return advertised capabilities for any desktop browser provider."""
    capabilities_getter = getattr(provider, "capabilities", None)
    if callable(capabilities_getter):
        return dict(capabilities_getter())
    return {
        "mode": getattr(provider, "mode", "extension"),
        "stable_targeting": bool(getattr(provider, "stable_targeting", False)),
        "supported_control_actions": list(_SUPPORTED_CONTROL_ACTIONS),
        "running": bool(getattr(provider, "running", False)),
    }


def _provider_result(action: str, result: CallToolResult, *, max_chars: int) -> BrowserProviderResult:
    if result.is_error:
        error_text = truncate_result_text(_result_text(result), max_chars=MAX_RESULT_CHARS)
        raise PlaywrightBrowserError(error_text or f"Playwright MCP action {action} failed.")
    text = truncate_result_text(_result_text(result), max_chars=max_chars)
    images = [block for block in result.content if isinstance(block, ImageContent)]
    image = _browser_image(images[0]) if images else None
    return BrowserProviderResult(
        payload={
            **_browser_capabilities(),
            "action": action,
            "provider": "playwright_mcp_extension",
            "result": text or "Playwright browser action completed.",
            "running": True,
            "status": "ok",
        },
        image=image,
    )


def _result_text(result: CallToolResult) -> str:
    text_parts = [block.text for block in result.content if isinstance(block, TextContent)]
    if result.structured_content is not None:
        text_parts.append(json.dumps(result.structured_content, sort_keys=True, ensure_ascii=False))
    return "\n\n".join(part for part in text_parts if part).strip()


def _browser_image(block: ImageContent) -> BrowserImage:
    try:
        content = base64.b64decode(block.data, validate=True)
    except ValueError as exc:
        msg = "Playwright MCP returned invalid base64 image data."
        raise PlaywrightBrowserError(msg) from exc
    return validated_browser_image(content, block.mime_type)


def _browser_image_file(path: Path, mime_type: str) -> BrowserImage:
    if not path.is_file():
        msg = "Playwright MCP did not create the requested screenshot file."
        raise PlaywrightBrowserError(msg)
    with path.open("rb") as image_file:
        content = image_file.read(MAX_IMAGE_BYTES + 1)
    return validated_browser_image(content, mime_type)


def validated_browser_image(content: bytes, mime_type: str) -> BrowserImage:
    """Validate browser image MIME type and byte bounds."""
    if mime_type not in {"image/jpeg", "image/png"}:
        msg = f"Playwright MCP returned unsupported image type: {mime_type}."
        raise PlaywrightBrowserError(msg)
    if not content or len(content) > MAX_IMAGE_BYTES:
        msg = f"Playwright MCP image must contain between 1 and {MAX_IMAGE_BYTES} bytes."
        raise PlaywrightBrowserError(msg)
    return BrowserImage(content=content, mime_type=mime_type)


def _result_max_chars(parameters: Mapping[str, object]) -> int:
    value = parameters.get("maxChars")
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return min(value, MAX_RESULT_CHARS)
    return MAX_RESULT_CHARS


def reject_unexpected_browser_params(parameters: Mapping[str, object], allowed: frozenset[str]) -> None:
    """Reject any keys outside the allowed browser parameter set."""
    unexpected = sorted(set(parameters) - allowed)
    if unexpected:
        msg = f"Unexpected browser parameters: {', '.join(unexpected)}."
        raise PlaywrightBrowserError(msg)


def required_browser_str(parameters: Mapping[str, object], key: str) -> str:
    """Read one required bounded non-empty string parameter."""
    value = optional_browser_str(parameters, key)
    if value is None:
        msg = f"Browser parameter {key} must be a non-empty string."
        raise PlaywrightBrowserError(msg)
    return value


def optional_browser_str(parameters: Mapping[str, object], key: str) -> str | None:
    """Read one optional bounded non-empty string parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or len(value) > 8_000:
        msg = f"Browser parameter {key} must be a non-empty string of at most 8000 characters."
        raise PlaywrightBrowserError(msg)
    return value.strip()


def optional_browser_positive_int(parameters: Mapping[str, object], key: str) -> int | None:
    """Read one optional strictly positive integer parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        msg = f"Browser parameter {key} must be a positive integer."
        raise PlaywrightBrowserError(msg)
    return value


def optional_browser_nonnegative_int(parameters: Mapping[str, object], key: str) -> int | None:
    """Read one optional non-negative integer parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        msg = f"Browser parameter {key} must be a non-negative integer."
        raise PlaywrightBrowserError(msg)
    return value


def optional_browser_bool(parameters: Mapping[str, object], key: str) -> bool | None:
    """Read one optional boolean parameter."""
    value = parameters.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        msg = f"Browser parameter {key} must be a boolean."
        raise PlaywrightBrowserError(msg)
    return value


def _browser_error(tool_name: str, exc: Exception) -> PlaywrightBrowserError:
    if isinstance(exc, PlaywrightBrowserError):
        return exc
    detail = f"Playwright MCP {tool_name} failed: {exc}"
    return PlaywrightBrowserError(truncate_result_text(detail, max_chars=MAX_RESULT_CHARS))


def truncate_result_text(text: str, *, max_chars: int) -> str:
    """Bound model-visible text by characters and its eventual nio JSON encoding."""
    candidate = text[:max_chars]
    truncated = len(candidate) < len(text)
    rendered = candidate.rstrip() + (_TRUNCATION_SUFFIX if truncated else "")
    if json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
        return rendered

    low = 0
    high = len(candidate)
    while low < high:
        midpoint = (low + high + 1) // 2
        rendered = candidate[:midpoint].rstrip() + _TRUNCATION_SUFFIX
        if json_string_size(rendered) <= MAX_RESULT_JSON_BYTES:
            low = midpoint
        else:
            high = midpoint - 1
    return candidate[:low].rstrip() + _TRUNCATION_SUFFIX


def json_string_size(value: str) -> int:
    """Return the bytes nio's default JSON encoder uses for one string value."""
    return len(json.dumps(value, separators=(",", ":")).encode())


__all__ = [
    "ALL_BROWSER_ACTIONS",
    "MAX_IMAGE_BYTES",
    "MAX_RESULT_CHARS",
    "MAX_RESULT_JSON_BYTES",
    "PLAYWRIGHT_MCP_PACKAGE",
    "STABLE_BROWSER_CONTROL_ACTIONS",
    "SUPPORTED_BROWSER_ACTIONS",
    "BrowserImage",
    "BrowserProvider",
    "BrowserProviderResult",
    "PlaywrightActionOutcomeUnknownError",
    "PlaywrightBrowserError",
    "PlaywrightMCPBrowserProvider",
    "browser_action_requires_control",
    "browser_provider_capabilities",
    "json_string_size",
    "optional_browser_bool",
    "optional_browser_nonnegative_int",
    "optional_browser_positive_int",
    "optional_browser_str",
    "reject_unexpected_browser_params",
    "required_browser_str",
    "truncate_result_text",
    "validated_browser_image",
]

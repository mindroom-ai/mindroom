"""Local media diagnostics honor the request policy before any adapter dispatch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from structlog.testing import capture_logs

from mindroom.llm.errors import InvalidRequest
from mindroom.llm.media import Audio, File, Image, Video
from mindroom.llm.messages import Message
from mindroom.llm.provider import Capabilities, ModelIdentity, ModelRequest, RequestOverrides, complete
from mindroom.providers.claude_code import adapter as claude_adapter
from mindroom.providers.claude_code import prompt as claude_prompt
from mindroom.providers.claude_code.session import SESSIONS as CLAUDE_SESSIONS
from mindroom.providers.claude_code.settings import ClaudeCodeSettings
from mindroom.providers.github_copilot import adapter as copilot_adapter
from mindroom.providers.github_copilot import prompt as copilot_prompt
from mindroom.providers.github_copilot.session import SESSIONS as COPILOT_SESSIONS
from mindroom.providers.github_copilot.settings import GitHubCopilotSettings
from mindroom.providers.session_prompt import Answer
from tests.providers.family_support import CLAUDE_DEPRECATION_FILTER, FAMILIES
from tests.providers.golden_support import Wire, hide_provider_environment, pipeline_provider

if TYPE_CHECKING:
    from collections.abc import Mapping

pytestmark = pytest.mark.filterwarnings(CLAUDE_DEPRECATION_FILTER)

_PATH_CANARY = "private-path-canary-4628"
_ERROR_CANARY = "private-error-canary-2947"
_CASES = [
    ("openai_chat", "image"),
    ("openai_chat", "audio"),
    ("openai_chat", "file"),
    ("openai_responses", "image"),
    ("openai_responses", "file"),
    ("anthropic", "image"),
    ("anthropic", "file"),
    ("gemini", "image"),
    ("gemini", "audio"),
    ("gemini", "video"),
    ("gemini", "file"),
    ("gemini_vertexai", "image"),
    ("gemini_vertexai", "file"),
    ("ollama", "image"),
]


def _local_message(path: Path, kind: str) -> Message:
    message = Message(role="user", content="Inspect the attachment.")
    if kind == "image":
        message.images = [Image(id="local-media", filepath=str(path), mime_type="image/png")]
    elif kind == "audio":
        message.audio = [Audio(id="local-media", filepath=str(path), format="wav")]
    elif kind == "video":
        message.videos = [Video(id="local-media", filepath=str(path), format="mp4")]
    else:
        message.files = [File(id="local-media", filepath=str(path), mime_type="application/pdf")]
    return message


def _local_path(tmp_path: Path, state: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / f"{_PATH_CANARY}.pdf"
    if state != "missing":
        path.write_bytes(b"" if state == "empty" else b"attachment")
    if state == "unreadable":
        original_open = Path.open

        def open_file(
            file_path: Path,
            mode: str = "r",
            buffering: int = -1,
            encoding: str | None = None,
            errors: str | None = None,
            newline: str | None = None,
        ) -> IO[Any]:
            if file_path == path:
                raise PermissionError(_ERROR_CANARY)
            return original_open(file_path, mode, buffering, encoding, errors, newline)

        # Only the filesystem boundary is faulted; formatting, adapters, and logging stay real.
        monkeypatch.setattr(Path, "open", open_file)
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize(("family", "kind"), _CASES)
@pytest.mark.parametrize("state", ["missing", "unreadable", "empty"])
@pytest.mark.parametrize("opt_out", [False, True])
async def test_local_media_diagnostics_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    kind: str,
    state: str,
    *,
    opt_out: bool,
) -> None:
    """Opt-out omits paths/errors, while omitted policy retains the ordinary diagnostics and media behavior."""
    hide_provider_environment(monkeypatch)
    spec = FAMILIES[family]
    wire = Wire(spec.reply())
    provider = pipeline_provider(spec.adapter(tmp_path, wire))
    path = _local_path(tmp_path, state, monkeypatch)
    before_send: list[list[dict[str, Any]]] = []

    async def on_send(_body: Mapping[str, Any]) -> None:
        before_send.append(list(logs))

    # Caller-owned retries expose the first read's failure instead of replacing the unreadable attachment.
    request = ModelRequest(
        messages=[_local_message(path, kind)],
        overrides=RequestOverrides(transient_retries="caller"),
        on_send=on_send,
    )
    if opt_out:
        request = replace(request, log_payloads=False)
    with capture_logs() as logs:
        if state == "empty":
            assert (await complete(provider, request)).content == "ok"
        else:
            with pytest.raises(InvalidRequest) as raised:
                await complete(provider, request)
            assert raised.value.rejected_media == frozenset({"local-media"})

    event = "media_file_empty" if state == "empty" else "media_file_unreadable"
    entries = [entry for entry in logs if entry["event"] == event]
    assert entries
    assert all(entry["kind"] == kind for entry in entries)
    if opt_out:
        assert _PATH_CANARY not in str(logs)
        assert _ERROR_CANARY not in str(logs)
        assert all("path" not in entry and "error" not in entry for entry in entries)
        if state != "empty":
            assert all(
                entry["error_type"] == ("PermissionError" if state == "unreadable" else "FileNotFoundError")
                for entry in entries
            )
    else:
        assert all(entry["path"] == str(path) for entry in entries)
        if state != "empty":
            assert all(
                (_ERROR_CANARY if state == "unreadable" else _PATH_CANARY) in entry["error"] for entry in entries
            )
    if state == "empty":
        assert len(wire.requests) == len(before_send) == 1
        assert entries[0] in before_send[0]
    else:
        assert not wire.requests
        assert not before_send


class _BeforeRuntimeError(Exception):
    """Stop at the process-start boundary without running an external runtime."""


@pytest.mark.asyncio
@pytest.mark.parametrize("family", ["claude_code", "github_copilot"])
@pytest.mark.parametrize("state", ["missing", "unreadable", "empty"])
@pytest.mark.parametrize("opt_out", [False, True])
async def test_native_adapter_local_media_before_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    state: str,
    *,
    opt_out: bool,
) -> None:
    """Application formatting must honor policy before native runtime startup, not just after on_send."""
    identity = ModelIdentity(id="test-model", provider=family)
    if family == "claude_code":
        provider = claude_adapter.ClaudeCodeProvider(
            identity=identity,
            capabilities=Capabilities(),
            settings=ClaudeCodeSettings(),
            storage_root=tmp_path,
            cli_path=None,
            scope=None,
        )
        pool = CLAUDE_SESSIONS
    else:
        provider = copilot_adapter.GitHubCopilotProvider(
            identity=identity,
            capabilities=Capabilities(),
            settings=GitHubCopilotSettings(),
            storage_root=tmp_path,
            cli_path=None,
            scope=None,
        )
        pool = COPILOT_SESSIONS
    start = AsyncMock(side_effect=_BeforeRuntimeError)
    monkeypatch.setattr(pool, "start", start)
    path = _local_path(tmp_path, state, monkeypatch)
    request = ModelRequest(messages=[_local_message(path, "image")])
    if opt_out:
        request = replace(request, log_payloads=False)
    with capture_logs() as logs, pytest.raises(_BeforeRuntimeError if state == "empty" else InvalidRequest):
        await complete(provider, request)
    entries = [entry for entry in logs if entry["event"].startswith("media_file_")]
    assert entries
    assert all(entry["kind"] == "image" for entry in entries)
    if opt_out:
        assert _PATH_CANARY not in str(logs)
        assert _ERROR_CANARY not in str(logs)
    else:
        assert _PATH_CANARY in str(entries)
        if state == "unreadable":
            assert _ERROR_CANARY in str(entries)
    assert start.await_count == (1 if state == "empty" else 0)


@pytest.mark.parametrize("family", ["claude_code", "github_copilot"])
@pytest.mark.parametrize("mode", ["user", "tool"])
@pytest.mark.parametrize("state", ["missing", "unreadable", "empty"])
@pytest.mark.parametrize("opt_out", [False, True])
def test_native_continuation_local_media(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    mode: str,
    state: str,
    *,
    opt_out: bool,
) -> None:
    """New user images and tool-result images keep the same policy when a session is continued."""
    path = _local_path(tmp_path, state, monkeypatch)
    message = _local_message(path, "image")
    answer = Answer("previous", ())
    answered = Message(role="assistant", content="previous")
    if mode == "tool":
        call = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        answered.tool_calls = [call]
        answer = Answer("previous", (("call-1", "lookup", "{}"),))
        message = replace(message, role="tool", tool_call_id="call-1", tool_name="lookup")
    prompt = claude_prompt if family == "claude_code" else copilot_prompt
    policy = {"log_payloads": False} if opt_out else {}
    with capture_logs() as logs:
        if state == "empty":
            assert prompt.plan_continuation(answer, [answered, message], family, **policy) is not None
        else:
            with pytest.raises(InvalidRequest):
                prompt.plan_continuation(answer, [answered, message], family, **policy)
    assert any(entry["event"].startswith("media_file_") for entry in logs)
    if opt_out:
        assert _PATH_CANARY not in str(logs)
        assert _ERROR_CANARY not in str(logs)
    else:
        assert _PATH_CANARY in str(logs)
        if state == "unreadable":
            assert _ERROR_CANARY in str(logs)

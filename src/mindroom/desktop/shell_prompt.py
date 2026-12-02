"""Local terminal approval for shell commands requested through a terminal-owned Desktop bridge."""

from __future__ import annotations

import asyncio
import os
import termios
import time
import unicodedata
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TextIO, cast

from mindroom.desktop.shell import INVISIBLE_CHARACTER

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

_CHOICES = "[a]pprove once, [r]eject, [5]/[15]/[60] minutes, [u]ntil stopped"
_POLL_SECONDS = 0.25
_MAX_ANSWER_BYTES = 256
_TIMED_MINUTES = {"5": 5, "15": 15, "60": 60}
_ESCAPES = {"\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
_NOT_INTERACTIVE = (
    "Standard input is not an interactive terminal, so nobody can approve shell commands here. "
    "Run `mindroom desktop run` in an interactive terminal to approve commands, or turn shell requests off "
    "with `mindroom desktop access --no-shell`."
)
_BACKGROUND = (
    "The bridge runs in the background of its terminal, so it cannot ask for approval now. "
    "Bring it to the foreground with `fg` to approve later commands."
)
_INPUT_CLOSED = (
    "Terminal input closed, so this and later shell requests are rejected. Restart "
    "`mindroom desktop run` in an interactive terminal to approve commands."
)


class _ShellApprovalControl(Protocol):
    """The local shell approval surface of a running bridge."""

    def local_status(self) -> dict[str, object]: ...

    def decide_local_shell(
        self,
        approval_id: str,
        *,
        approved: bool,
        auto_approve_seconds: int,
        auto_approve_until_revoked: bool = False,
    ) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class _ShellApprovalChoice:
    """One local answer to the pending shell request."""

    approved: bool
    auto_approve_seconds: int = 0
    until_revoked: bool = False


_REJECT = _ShellApprovalChoice(approved=False)


def _parse_shell_approval(answer: str) -> _ShellApprovalChoice | None:
    """Map exactly one listed answer to a decision; anything else is no answer."""
    answer = answer.strip().lower()
    if answer == "a":
        return _ShellApprovalChoice(approved=True)
    if answer == "r":
        return _REJECT
    if answer == "u":
        return _ShellApprovalChoice(approved=True, until_revoked=True)
    minutes = _TIMED_MINUTES.get(answer)
    return _ShellApprovalChoice(approved=True, auto_approve_seconds=minutes * 60) if minutes else None


def _escape_terminal_text(value: str) -> str:
    """Show controls, format and invisible characters, spaces other than the ASCII space, and backslashes as escapes."""
    return "".join(_escaped_character(character) for character in value)


def _escaped_character(character: str) -> str:
    if character in _ESCAPES:
        return _ESCAPES[character]
    # Look-alike, wide, and invisible characters could disguise a command or pad it past the visible rows.
    if character == " " or (
        not INVISIBLE_CHARACTER.fullmatch(character) and not unicodedata.category(character).startswith(("C", "Z"))
    ):
        return character
    code = ord(character)
    if code <= 0xFF:
        return f"\\x{code:02x}"
    return f"\\u{code:04x}" if code <= 0xFFFF else f"\\U{code:08x}"


def auto_approval_notice(minutes: int | None) -> str:
    """Describe a local auto-approval grant, including every caller it covers and how it ends."""
    duration = (
        f"for {minutes} minute{'s' if minutes != 1 else ''}, until it expires, is revoked, or the bridge stops"
        if minutes is not None
        else "until it is revoked or the bridge stops"
    )
    return (
        "Shell commands from every locally allowed requester and agent are approved automatically "
        f"{duration}. Press Ctrl-C to stop the bridge and revoke it."
    )


def _counted(count: int, noun: str) -> str:
    return f"{count} {noun}{'s' if count != 1 else ''}"


def _describe_pending_request(pending: Mapping[str, object], *, now: float) -> str:
    command = str(pending["command"])
    fields = {
        "Requester": str(pending["requester_id"]),
        "Agent": str(pending["agent_name"]),
    }
    if isinstance(controller_key := pending.get("controller_key"), str) and controller_key:
        fields["Controller"] = controller_key
    fields["Working directory"] = str(pending["cwd"])
    fields["Command"] = command
    shown = {label: _escape_terminal_text(value) for label, value in fields.items()}
    expires_in = max(0, round(cast("int", pending["expires_at_ms"]) / 1000 - now))
    lines = [
        "",
        f"Shell command request {_escape_terminal_text(str(pending['request_id']))} (expires in {expires_in} s):",
        *(f"  {label}: {value}" for label, value in shown.items()),
        "It runs as your user account with its full access, including files outside selected folders and the network.",
    ]
    if shown != fields:
        lines.append("Control, formatting, invisible, non-ASCII space, and backslash characters are shown escaped.")
    if non_ascii := [label for label, value in fields.items() if not value.isascii()]:
        # Look-alike letters and punctuation, such as Cyrillic U+0430 or U+2024, read as an ASCII host or path.
        lines.append(
            "This request contains non-ASCII characters that can look like ASCII. The same fields with them escaped:",
        )
        lines.extend(
            f"  {label}: {shown[label].encode('ascii', 'backslashreplace').decode('ascii')}" for label in non_ascii
        )
    lines.append("Timed and until-stopped choices also approve later commands from every allowed requester and agent.")
    # Next to the choices, so a command too long for the screen cannot hide its start above the visible rows.
    command_lines = command.count("\n") + 1
    lines.append(
        f"The command is {_counted(len(command), 'character')} on {_counted(command_lines, 'line')}; "
        "read all of it before answering.",
    )
    return "\n".join(lines) + "\n"


def _confirmation(choice: _ShellApprovalChoice) -> str:
    if not choice.approved:
        return "Rejected; the command will not run."
    if choice.until_revoked:
        return f"Approved. {auto_approval_notice(None)}"
    if choice.auto_approve_seconds:
        return f"Approved. {auto_approval_notice(choice.auto_approve_seconds // 60)}"
    return "Approved once; the command runs now."


def _pending_request(control: _ShellApprovalControl) -> dict[str, object] | None:
    shell = control.local_status().get("shell")
    pending = cast("dict[str, object]", shell).get("pending") if isinstance(shell, dict) else None
    return cast("dict[str, object]", pending) if isinstance(pending, dict) else None


def _approval_id(pending: Mapping[str, object]) -> str | None:
    approval_id = pending.get("approval_id")
    return approval_id if isinstance(approval_id, str) and approval_id.strip() else None


def _pending_approval_id(control: _ShellApprovalControl) -> str | None:
    pending = _pending_request(control)
    return _approval_id(pending) if pending is not None else None


def _write(output: TextIO, text: str) -> None:
    output.write(text)
    output.flush()


class _RequestGoneError(Exception):
    """The pending request was settled elsewhere before an answer arrived."""


class _BackgroundTerminalError(Exception):
    """Reading this terminal now would stop the whole bridge process."""


def _in_background(input_fd: int) -> bool:
    """Report whether this process is a background job of the terminal, where reading it stops the process."""
    try:
        return os.tcgetpgrp(input_fd) != os.getpgrp()
    except OSError:
        # Not this process's controlling terminal, so job control cannot stop it.
        return False


def _line_reader(input_fd: int, line: asyncio.Future[str | None]) -> Callable[[], None]:
    """Build a readiness callback that settles *line* with one bounded line, or None at end of input."""
    buffer = bytearray()

    def on_readable() -> None:
        try:
            chunk = os.read(input_fd, _MAX_ANSWER_BYTES)
        except (BlockingIOError, InterruptedError):
            return
        except OSError:
            chunk = b""
        if line.done():
            return
        if not chunk:
            line.set_result(None)
            return
        buffer.extend(chunk)
        if b"\n" in buffer:
            line.set_result(bytes(buffer.split(b"\n", 1)[0]).decode(errors="replace"))
        elif len(buffer) > _MAX_ANSWER_BYTES:
            line.set_result("")

    return on_readable


async def _read_answer(control: _ShellApprovalControl, approval_id: str, input_fd: int) -> str | None:
    """Read one line typed after the prompt, or None at end of input, while the request is still pending."""
    loop = asyncio.get_running_loop()
    if _in_background(input_fd):
        raise _BackgroundTerminalError
    # Anything typed or queued before this prompt is not an answer to it.
    with suppress(OSError, termios.error):
        termios.tcflush(input_fd, termios.TCIFLUSH)
    line: asyncio.Future[str | None] = loop.create_future()
    loop.add_reader(input_fd, _line_reader(input_fd, line))
    try:
        while True:
            if _pending_approval_id(control) != approval_id:
                raise _RequestGoneError
            if line.done():
                return line.result()
            if _in_background(input_fd):
                raise _BackgroundTerminalError
            await asyncio.wait({line}, timeout=_POLL_SECONDS)
    finally:
        loop.remove_reader(input_fd)


async def _ask(
    control: _ShellApprovalControl,
    approval_id: str,
    input_fd: int,
    output: TextIO,
) -> _ShellApprovalChoice | None:
    """Ask until a listed answer arrives; None means terminal input closed."""
    while True:
        _write(output, f"{_CHOICES}: ")
        answer = await _read_answer(control, approval_id, input_fd)
        if answer is None:
            return None
        choice = _parse_shell_approval(answer)
        if choice is not None:
            return choice
        _write(output, "Answer a, r, 5, 15, 60, or u.\n")


def _decide(control: _ShellApprovalControl, approval_id: str, choice: _ShellApprovalChoice, output: TextIO) -> None:
    try:
        control.decide_local_shell(
            approval_id,
            approved=choice.approved,
            auto_approve_seconds=choice.auto_approve_seconds,
            auto_approve_until_revoked=choice.until_revoked,
        )
    except ValueError as exc:
        _write(output, f"The shell request is no longer pending: {exc}\n")
        return
    _write(output, f"{_confirmation(choice)}\n")


async def serve_terminal_shell_approvals(
    control: _ShellApprovalControl,
    *,
    input_fd: int | None,
    output: TextIO,
) -> None:
    """Show each pending shell request and settle it only with an answer typed at this terminal.

    Terminal input is read only while a request is pending and only after its prompt; without an
    interactive terminal every request is rejected.
    """
    interactive = input_fd is not None and os.isatty(input_fd)
    # A request whose decision failed, for example on expiry, can still look pending; never ask twice.
    decided: str | None = None
    while True:
        pending = _pending_request(control)
        if pending is None or (approval_id := _approval_id(pending)) is None or approval_id == decided:
            await asyncio.sleep(_POLL_SECONDS)
            continue
        decided = approval_id
        _write(output, _describe_pending_request(pending, now=time.time()))
        if not interactive or input_fd is None:
            _write(output, f"{_NOT_INTERACTIVE}\n")
            _decide(control, approval_id, _REJECT, output)
            continue
        try:
            choice = await _ask(control, approval_id, input_fd, output)
        except _RequestGoneError:
            _write(output, "\nThe shell request is no longer pending.\n")
            continue
        except _BackgroundTerminalError:
            _write(output, f"\n{_BACKGROUND}\n")
            choice = _REJECT
        if choice is None:
            interactive = False
            _write(output, f"\n{_INPUT_CLOSED}\n")
            choice = _REJECT
        _decide(control, approval_id, choice, output)


__all__ = ["auto_approval_notice", "serve_terminal_shell_approvals"]

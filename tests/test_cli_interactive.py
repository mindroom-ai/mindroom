"""Tests for the prompts that interactive setup asks in a terminal."""

from __future__ import annotations

import errno
import fcntl
import os
import pty
import resource
import selectors
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import typer
from click.testing import CliRunner
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from mindroom.cli import interactive
from tests.process_helpers import ensure_high_fd_headroom

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import IO

_CHOICES = (("openai", "OpenAI"), ("anthropic", "Anthropic"), ("ollama", "Ollama"))
_DOWN = "\x1b[B"
_ENTER = "\r"
_CTRL_C = "\x03"


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], None]]:
    """Answer arrow-key prompts with typed keys, as a person at a terminal would."""
    monkeypatch.setattr(interactive, "_arrow_keys_work", lambda: True)
    with create_pipe_input() as pipe, create_app_session(input=pipe, output=DummyOutput()):
        yield pipe.send_text


def test_select_moves_from_the_first_choice_with_arrow_keys(keys: Callable[[str], None]) -> None:
    """The pointer starts on the first choice, so two steps down pick the third."""
    keys(_DOWN + _DOWN + _ENTER)

    assert interactive.select("Provider?", _CHOICES) == "ollama"


def test_select_returns_the_first_choice_on_enter(keys: Callable[[str], None]) -> None:
    """Enter alone accepts the first choice, which is the default."""
    keys(_ENTER)

    assert interactive.select("Provider?", _CHOICES) == "openai"


def test_secret_returns_the_typed_text(keys: Callable[[str], None]) -> None:
    """Hidden input still returns what was typed."""
    keys("sk-test" + _ENTER)

    assert interactive.secret("API key") == "sk-test"


def test_secret_returns_empty_text_on_enter(keys: Callable[[str], None]) -> None:
    """Enter alone skips the hidden prompt."""
    keys(_ENTER)

    assert interactive.secret("API key") == ""


def test_text_returns_typed_text_and_default_on_enter(keys: Callable[[str], None]) -> None:
    """Typed text wins over a default, and Enter alone returns the default."""
    keys("acme.example" + _ENTER)
    assert interactive.text("Server", default="http://localhost:8008") == "acme.example"

    keys(_ENTER)
    assert interactive.text("Server", default="http://localhost:8008") == "http://localhost:8008"


@pytest.mark.parametrize(("typed", "expected"), [("n" + _ENTER, False), ("y" + _ENTER, True), (_ENTER, True)])
def test_confirm_reads_yes_no_and_the_default(keys: Callable[[str], None], typed: str, expected: bool) -> None:
    """An answer is confirmed with Enter, as in a line prompt, and Enter alone takes the default."""
    keys(typed)

    assert interactive.confirm("Continue?", default=True) is expected


def test_confirm_answer_waits_for_enter(keys: Callable[[str], None]) -> None:
    """A yes/no answer counts only on Enter, so a corrected key wins and nothing is left for the next question."""
    keys("y" + "n" + _ENTER)

    assert interactive.confirm("Is this your account?", default=True) is False


def test_confirm_answers_only_its_own_question(keys: Callable[[str], None]) -> None:
    """Keys left after an answer, such as a second Enter, must not answer the next question, such as a login service."""
    keys("y" + _ENTER + _ENTER)
    assert interactive.confirm("Is this your account?", default=True) is True

    keys("n" + _ENTER)
    assert interactive.confirm("Run MindRoom in the background?", default=True) is False


@pytest.mark.parametrize(
    "ask",
    [
        lambda: interactive.select("Provider?", _CHOICES),
        lambda: interactive.text("Server"),
        lambda: interactive.secret("API key"),
        lambda: interactive.confirm("Continue?", default=True),
    ],
)
def test_ctrl_c_aborts_like_a_line_prompt(keys: Callable[[str], None], ask: Callable[[], object]) -> None:
    """Ctrl+C raises the same abort as typer's prompts, so callers handle both alike."""
    keys(_CTRL_C)

    with pytest.raises(typer.Abort):
        ask()


def test_piped_input_answers_line_prompts() -> None:
    """Arrow-key prompts would silently take the default from a pipe, so piped answers get line prompts."""
    with CliRunner().isolation(input="ollama\nexample.com\nsk-test\nn\n"):
        assert interactive.select("Provider?", _CHOICES) == "ollama"
        assert interactive.text("Server") == "example.com"
        assert interactive.secret("API key") == "sk-test"
        assert interactive.confirm("Continue?", default=True) is False


def test_piped_select_asks_again_after_an_unknown_choice() -> None:
    """A line answer must name one of the choices."""
    with CliRunner().isolation(input="gemini\nanthropic\n") as (_, _, output):
        assert interactive.select("Provider?", _CHOICES) == "anthropic"
        assert b"is not one of" in output.getvalue()


def test_terminal_is_interactive_requires_stdin_and_stdout_ttys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Services and piped runs never get arrow-key prompts, even when only one stream is a terminal."""
    for stdin_tty, stdout_tty, expected in ((True, True, True), (True, False, False), (False, True, False)):
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda value=stdin_tty: value))
        monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda value=stdout_tty: value))
        assert interactive.terminal_is_interactive() is expected


@pytest.mark.parametrize(("term", "expected"), [("xterm-256color", True), ("dumb", False), ("unknown", False)])
def test_dumb_terminals_get_line_prompts(monkeypatch: pytest.MonkeyPatch, term: str, expected: bool) -> None:
    """Terminals such as Emacs shell buffers cannot draw arrow-key prompts, so they get line prompts."""
    monkeypatch.setattr(interactive, "terminal_is_interactive", lambda: True)
    monkeypatch.setenv("TERM", term)

    assert interactive._arrow_keys_work() is expected


def _wait_until_readable(stream: IO[str], *, timeout: float) -> bool:
    """Poll the PTY without select()'s fd limit or kqueue's PTY errors on macOS."""
    with selectors.PollSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        return bool(selector.select(timeout))


@pytest.mark.parametrize("high_fd", [False, True], ids=["default-fd", "high-fd"])
def test_keys_typed_before_a_prompt_are_not_its_answer(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    *,
    high_fd: bool,
) -> None:
    """An Enter pressed while pairing waits must not accept "Is this your account?" once it appears."""
    min_fd = 1024  # FD_SETSIZE on Linux and macOS.
    if high_fd:
        ensure_high_fd_headroom(request, resource, min_fd)

    primary, secondary = pty.openpty()
    try:
        if high_fd:
            try:
                fd = fcntl.fcntl(secondary, fcntl.F_DUPFD_CLOEXEC, min_fd)
            except OSError as exc:
                if exc.errno in {errno.EMFILE, errno.EINVAL}:
                    pytest.skip("No free file descriptor >= FD_SETSIZE")
                raise
            os.close(secondary)
            secondary = fd
            assert secondary >= min_fd
        with os.fdopen(secondary, "r", closefd=False) as terminal_input:
            monkeypatch.setattr(sys, "stdin", terminal_input)
            os.write(primary, b"\r")
            assert _wait_until_readable(terminal_input, timeout=1)

            interactive._discard_typeahead()

            assert not _wait_until_readable(terminal_input, timeout=0)
    finally:
        os.close(secondary)
        os.close(primary)


def test_every_prompt_discards_typeahead_before_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each prompt drops earlier keys before it reads, so none of them answers with a stray Enter."""
    events: list[str] = []

    def ask(*_args: object, default: object, **_kwargs: object) -> object:
        events.append("ask")
        return default

    monkeypatch.setattr(interactive, "_discard_typeahead", lambda: events.append("discard"))
    monkeypatch.setattr(typer, "prompt", ask)
    monkeypatch.setattr(typer, "confirm", ask)

    interactive.select("Provider?", _CHOICES)
    interactive.text("Server")
    interactive.secret("API key")
    interactive.confirm("Continue?", default=True)

    assert events == ["discard", "ask"] * 4


def test_windows_drains_the_console_input_without_termios(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no termios, so the keys waiting in the console are read off instead."""
    waiting_keys = ["y", "\r"]
    console_input = SimpleNamespace(kbhit=lambda: bool(waiting_keys), getwch=waiting_keys.pop)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", console_input)
    # Importing termios would now raise, as it does on Windows.
    monkeypatch.setitem(sys.modules, "termios", None)

    interactive._discard_typeahead()

    assert waiting_keys == []


def test_piped_answers_survive_the_typeahead_discard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only terminal input is discarded; answers piped in ahead of time, as in `mindroom config init < answers`, stay."""
    read_end, write_end = os.pipe()
    os.write(write_end, b"n\n")
    os.close(write_end)
    with os.fdopen(read_end, "r") as piped_input:
        monkeypatch.setattr(sys, "stdin", piped_input)

        interactive._discard_typeahead()

        assert piped_input.readline() == "n\n"


def test_select_skips_separator_with_arrow_keys_and_piped_input(keys: Callable[[str], None]) -> None:
    """Separators act as non-selectable dividers in arrow-key prompts."""
    choices = (
        ("codex", "Codex"),
        interactive.Separator("Other providers"),
        ("openai", "OpenAI"),
    )
    keys(_DOWN + _ENTER)
    assert interactive.select("Provider?", choices) == "openai"


def test_select_skips_separator_when_piped() -> None:
    """Piped line prompts omit separators from click.Choice and use the first selectable choice as default."""
    choices = (
        interactive.Separator("Recommended"),
        ("codex", "Codex"),
        interactive.Separator("Other providers"),
        ("openai", "OpenAI"),
    )
    with CliRunner().isolation(input="\n"):
        assert interactive.select("Provider?", choices) == "codex"

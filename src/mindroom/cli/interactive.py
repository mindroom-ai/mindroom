"""Prompts and step headers for the setup that a person answers in a terminal."""

from __future__ import annotations

import os
import sys
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import click
import typer
from rich.console import Group, NewLine
from rich.rule import Rule

if TYPE_CHECKING:
    from collections.abc import Sequence

    from questionary import Question

__all__ = ["Separator", "confirm", "secret", "section", "select", "terminal_is_interactive", "text"]


def section(title: str) -> Group:
    """Return the header, after one blank line, that starts one setup step."""
    return Group(NewLine(), Rule(f"[bold]{title}[/bold]", align="left", style="green"))


@dataclass(frozen=True, slots=True)
class Separator:
    """Visual divider in `select()` choices; rendered by questionary and skipped in piped prompts."""

    title: str = ""


def select[Value: str](message: str, choices: Sequence[tuple[Value, str] | Separator]) -> Value:
    """Return the value of the `(value, title)` choice picked with the arrow keys, or typed by value when piped.

    The first selectable choice is the default; questionary would mark any other default as picked next to the pointer.
    """
    selectable = [entry for entry in choices if not isinstance(entry, Separator)]
    _discard_typeahead()
    if _arrow_keys_work():
        import questionary  # noqa: PLC0415  # lazy: prompt_toolkit loads only for prompts

        questionary_choices: list[questionary.Choice | questionary.Separator] = [
            questionary.Separator(f"── {entry.title} ──" if entry.title else None)
            if isinstance(entry, Separator)
            else questionary.Choice(entry[1], value=entry[0])
            for entry in choices
        ]
        picked = _ask(
            questionary.select(
                message,
                choices=questionary_choices,
                # The pointed choice gets the green of the setup headers; questionary leaves it unstyled.
                style=questionary.Style([("pointer", "fg:ansigreen bold"), ("highlighted", "fg:ansigreen bold")]),
            ),
        )
    else:
        picked = typer.prompt(
            message,
            default=selectable[0][0],
            type=click.Choice([value for value, _ in selectable]),
        )
    return next(value for value, _ in selectable if value == picked)


def text(message: str, *, default: str = "") -> str:
    """Return text typed after `message`, or `default` when Enter is pressed alone."""
    _discard_typeahead()
    if _arrow_keys_work():
        import questionary  # noqa: PLC0415  # lazy: prompt_toolkit loads only for prompts

        prompt_message = f"{message} [{default}]" if default else message
        answer = str(_ask(questionary.text(prompt_message)))
        return answer or default
    return str(typer.prompt(message, default=default, show_default=bool(default)))


def secret(message: str) -> str:
    """Return hidden text typed after `message`, or an empty string when Enter is pressed alone."""
    _discard_typeahead()
    if _arrow_keys_work():
        import questionary  # noqa: PLC0415  # lazy: prompt_toolkit loads only for prompts

        return str(_ask(questionary.password(message)))
    return typer.prompt(message, default="", show_default=False, hide_input=True)


def confirm(message: str, *, default: bool) -> bool:
    """Return whether the yes/no question was answered yes."""
    _discard_typeahead()
    if _arrow_keys_work():
        import questionary  # noqa: PLC0415  # lazy: prompt_toolkit loads only for prompts

        # Like a line prompt, an answer waits for Enter; otherwise the Enter typed after `y` answers the next question.
        return _ask(questionary.confirm(message, default=default, auto_enter=False)) is True
    return typer.confirm(message, default=default)


def terminal_is_interactive() -> bool:
    """Whether a person can answer prompts and see their output; services, Docker, and the macOS app cannot."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def _arrow_keys_work() -> bool:
    """Whether arrow-key prompts work here; they take defaults from piped input and cannot draw in dumb terminals."""
    return terminal_is_interactive() and os.environ.get("TERM", "").lower() not in {"dumb", "unknown"}


def _discard_typeahead() -> None:
    """Drop keys typed into the terminal before a prompt appeared, such as an Enter pressed while pairing waited.

    Piped input is no terminal, so answers piped in ahead of time stay.
    """
    # Each platform imports only its own terminal module, which the other platform lacks.
    if sys.platform == "win32":
        import msvcrt  # noqa: PLC0415

        while msvcrt.kbhit():
            msvcrt.getwch()
        return
    import termios  # noqa: PLC0415

    with suppress(OSError, termios.error):
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def _ask(question: Question) -> object:
    """Ask `question`, raising `typer.Abort` on Ctrl+C or end of input the way typer's prompts do."""
    from prompt_toolkit.input.typeahead import clear_typeahead  # noqa: PLC0415  # lazy: loaded with questionary

    # prompt_toolkit replays keys an earlier prompt read but did not use, such as a second Enter; they are not answers.
    clear_typeahead(question.application.input)
    try:
        return question.unsafe_ask()
    except (KeyboardInterrupt, EOFError):
        raise typer.Abort from None

"""CLI console fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

    from rich.console import Console


def _cli_consoles() -> tuple[Console, ...]:
    from mindroom.cli import config, desktop, service  # noqa: PLC0415

    return (
        config.console,
        config._err_console,
        desktop._console,
        desktop._error_console,
        service._console,
        service._err_console,
    )


@pytest.fixture
def wide_cli_consoles(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the CLI's consoles at a width no output line with a temporary path reaches.

    `normalize_console_output` rejoins a line wrapped at a space without that space, so a temporary path in the middle
    of a line breaks the assertion at some path lengths. The CLI builds its consoles at import, which fixes a `COLUMNS`
    exported when pytest starts, and with `FORCE_COLOR` set the root conftest's dumb terminal makes Rich use 80 columns.
    Rich takes a pinned width and height before either.
    """
    for console in _cli_consoles():
        monkeypatch.setattr(console, "_width", 1000)
        monkeypatch.setattr(console, "_height", 25)


@pytest.fixture
def narrow_markup_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Return a folder whose path Rich would read as markup and that passes 80 columns, with the CLI at 80 columns.

    On a console that reads the path as markup, `[work]` disappears and `[/x]` raises `MarkupError`.
    """
    directory = tmp_path / "[work]" / "[" / "x]" / ("a-folder-name-that-pushes-the-path-past-eighty-columns-" * 2)
    directory.mkdir(parents=True)
    for console in _cli_consoles():
        monkeypatch.setattr(console, "_width", 80)
    return directory

"""Locate the installed Monty worker shared by the Python sandbox and scheduled checks."""

from __future__ import annotations

import os
import site
import sys
import sysconfig
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


def _monty_binary_candidates(name: str) -> Iterator[Path]:
    # The selected runtime distribution can live outside the worker's virtualenv.
    try:
        runtime = importlib_metadata.distribution("pydantic-monty-runtime")
    except importlib_metadata.PackageNotFoundError:
        pass
    else:
        for entry in runtime.files or ():
            if entry.name == name:
                yield Path(str(runtime.locate_file(entry))).absolute()

    directories: list[Path] = []
    if executable := sys.executable:
        directories.append(Path(executable).absolute().parent)
    if scripts := sysconfig.get_path("scripts"):
        directories.append(Path(scripts).absolute())
    if sys.prefix == sys.base_prefix and site.ENABLE_USER_SITE:
        user_scheme = sysconfig.get_preferred_scheme("user")
        directories.append(Path(sysconfig.get_path("scripts", scheme=user_scheme)).absolute())
    # A symlinked base interpreter is only a fallback; prefer the active install's worker.
    if executable:
        directories.append(Path(executable).resolve().parent)
    yield from (directory / name for directory in dict.fromkeys(directories))


def resolve_monty_binary() -> Path:
    """Find the installed worker without trusting ambient MONTY_BIN or PATH."""
    name = "monty.exe" if sys.platform == "win32" else "monty"
    for candidate in _monty_binary_candidates(name):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    msg = "Could not find the Monty executable; reinstall the python-sandbox extra."
    raise FileNotFoundError(msg)

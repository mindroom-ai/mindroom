"""Small PATH launchers for the agent CLI, independent of shell and worker routing."""

from __future__ import annotations

import os
import shlex
import sys
import tempfile
from pathlib import Path

__all__ = ["append_agent_cli_path", "local_agent_cli_bin_dir"]


def _ensure_launcher(bin_dir: Path, name: str, script: str) -> None:
    launcher = bin_dir / name
    # -P keeps a checkout in the shell's working directory from shadowing the installed package.
    contents = f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -P -c {shlex.quote(script)} "$@"\n'
    if launcher.is_file() and launcher.read_text(encoding="utf-8") == contents and os.access(launcher, os.X_OK):
        return

    bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=bin_dir, delete=False) as temp:
            staged = Path(temp.name)
            temp.write(contents)
        staged.chmod(0o700)
        staged.replace(launcher)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def local_agent_cli_bin_dir(storage_root: Path) -> str:
    """Expose `mindroom-agent` and `apply_patch` without adding MindRoom's whole environment to PATH.

    It lives in MindRoom's own storage rather than shared temp, where another local user
    could recreate the name with their own programs after a temp cleaner removed it.
    """
    bin_dir = storage_root / "agent_cli_bin"
    _ensure_launcher(
        bin_dir,
        "mindroom-agent",
        "import sys; from mindroom.agent_cli.main import main; sys.exit(main())",
    )
    _ensure_launcher(
        bin_dir,
        "apply_patch",
        "import sys; from mindroom.agent_cli.apply_patch import main; sys.exit(main())",
    )
    return str(bin_dir)


def append_agent_cli_path(storage_root: Path, path: str) -> str:
    """Make the runner's CLI available without overriding worker or workspace PATH entries."""
    launcher_bin = local_agent_cli_bin_dir(storage_root)
    if launcher_bin in path.split(os.pathsep):
        return path
    return f"{path}{os.pathsep}{launcher_bin}" if path else launcher_bin

"""Private stdlib-only entry point for one supervised background script."""

from __future__ import annotations

import hashlib
import os
import runpy
import secrets
import signal
import stat
import sys
from pathlib import Path

from mindroom.path_confinement import open_directory_within_root, resolve_path_within_root
from mindroom.runtime_env_policy import CONTROL_STATE_PATH_ENV
from mindroom.script_runs.launch_contract import (
    ENTRY_ENV,
    FRESH_ATTEMPT_FILE_NAME,
    MAX_SOURCE_BYTES,
    MAX_TOKEN_BYTES,
    SNAPSHOT_ROOT_ENV,
    SOURCE_DIGEST_ENV,
    TOKEN_PATH_ENV,
    WORKSPACE_ROOT_ENV,
)
from mindroom.workflow import run_workflow

__all__ = []


def _validated_file(
    raw_path: str,
    *,
    workspace_root: Path,
    label: str,
    byte_limit: int,
) -> Path:
    path = Path(raw_path)
    if path.is_symlink():
        msg = f"{label} must not be a symbolic link."
        raise ValueError(msg)
    try:
        resolved = resolve_path_within_root(workspace_root, path, symlinks="internal", strict=True)
    except ValueError as exc:
        msg = f"{label} must stay inside the worker workspace."
        raise ValueError(msg) from exc
    metadata = resolved.stat()
    if not stat.S_ISREG(metadata.st_mode):
        msg = f"{label} must be a regular file."
        raise ValueError(msg)
    if metadata.st_size <= 0 or metadata.st_size > byte_limit:
        msg = f"{label} exceeds its supported size."
        raise ValueError(msg)
    return resolved


def _validate_source_digest(source_path: Path) -> None:
    expected_digest = os.environ.get(SOURCE_DIGEST_ENV, "")
    actual_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if not expected_digest or not secrets.compare_digest(actual_digest, expected_digest):
        msg = "Script source digest does not match the launch receipt."
        raise ValueError(msg)


def _has_fresh_attempt_marker(snapshot_root: Path, source_path: Path) -> bool:
    try:
        with open_directory_within_root(snapshot_root, source_path.parent.relative_to(snapshot_root)) as directory:
            metadata = os.stat(FRESH_ATTEMPT_FILE_NAME, dir_fd=directory, follow_symlinks=False)
            return stat.S_ISREG(metadata.st_mode)
    except OSError:
        # An absent or inaccessible hint keeps the ordinary reconnect budget.
        return False


def _handle_sigterm(_signum: int, _frame: object) -> None:
    raise SystemExit(128 + signal.SIGTERM)


def _trusted_token_entry(raw_path: str, *, workspace_root: Path) -> Path | None:
    candidate = Path(os.path.abspath(raw_path))  # noqa: PTH100 - resolving would follow the token symlink.
    if candidate == workspace_root or not candidate.is_relative_to(workspace_root):
        return None
    return candidate


def _remove_token_entry(token_entry: Path | None, *, workspace_root: Path) -> None:
    if token_entry is None:
        return
    try:
        with open_directory_within_root(workspace_root, token_entry.parent.relative_to(workspace_root)) as directory:
            metadata = os.stat(token_entry.name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISREG(metadata.st_mode) or stat.S_ISLNK(metadata.st_mode):
                os.unlink(token_entry.name, dir_fd=directory)
    except OSError:
        return


def _main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("Usage: python -m mindroom.script_runs.shim SOURCE_PATH TOKEN_PATH", file=sys.stderr)
        return 2

    raw_workspace_root = os.environ.get(WORKSPACE_ROOT_ENV, "").strip()
    if not raw_workspace_root:
        msg = f"{WORKSPACE_ROOT_ENV} must be set for a supervised script run."
        raise ValueError(msg)
    workspace_root = Path(raw_workspace_root).resolve(strict=True)
    if not workspace_root.is_dir():
        msg = f"{WORKSPACE_ROOT_ENV} must name a directory."
        raise ValueError(msg)
    raw_snapshot_root = os.environ.get(SNAPSHOT_ROOT_ENV, "").strip() or raw_workspace_root
    snapshot_root = Path(raw_snapshot_root).resolve(strict=True)
    token_entry = _trusted_token_entry(argv[2], workspace_root=snapshot_root)
    try:
        token_path = _validated_file(
            argv[2],
            workspace_root=snapshot_root,
            label="Script capability file",
            byte_limit=MAX_TOKEN_BYTES,
        )
        source_path = _validated_file(
            argv[1],
            workspace_root=snapshot_root,
            label="Script source",
            byte_limit=MAX_SOURCE_BYTES,
        )
        if Path(os.environ.get(TOKEN_PATH_ENV, "")).resolve(strict=True) != token_path:
            msg = "Script capability path does not match the launch environment."
            raise ValueError(msg)
        _validate_source_digest(source_path)
        os.environ.pop(CONTROL_STATE_PATH_ENV, None)
        signal.signal(signal.SIGTERM, _handle_sigterm)
        # Launched with `-P`: the script may import workspace modules, after installed ones.
        sys.path.append(str(workspace_root))
        # The script takes no arguments; keep the shim's own source and capability paths out of its argv.
        sys.argv = [str(source_path)]
        if os.environ.get(ENTRY_ENV) == "workflow":
            run_workflow(str(source_path), fresh_attempt=_has_fresh_attempt_marker(snapshot_root, source_path))
        else:
            runpy.run_path(str(source_path), run_name="__main__")
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        _remove_token_entry(token_entry, workspace_root=snapshot_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv))

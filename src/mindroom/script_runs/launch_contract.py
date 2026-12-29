"""Facts shared by script launchers, the shim that starts a script, the SDK inside it, and the broker of its calls.

The shim and the SDK run in the script's own process, so this module imports only the standard library.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

__all__ = [
    "CAPABILITY_FILE_NAME",
    "ENTRY_ENV",
    "FRESH_ATTEMPT_FILE_NAME",
    "GATEWAY_URL_ENV",
    "MAX_SCRIPT_TOOL_REQUEST_BYTES",
    "MAX_SOURCE_BYTES",
    "MAX_TOKEN_BYTES",
    "RUN_ID_ENV",
    "SNAPSHOT_ROOT_ENV",
    "SOURCE_DIGEST_ENV",
    "SOURCE_FILE_NAME",
    "TOKEN_PATH_ENV",
    "WORKFLOW_FINISH_ACK_LOST_EXIT_CODE",
    "WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE",
    "WORKFLOW_INITIAL_CONTINUATION",
    "WORKFLOW_SUPERSEDED_EXIT_CODE",
    "WORKSPACE_ROOT_ENV",
    "digest_arguments",
    "snapshot_dir",
]

GATEWAY_URL_ENV = "MINDROOM_SCRIPT_GATEWAY_URL"
RUN_ID_ENV = "MINDROOM_SCRIPT_RUN_ID"
SOURCE_DIGEST_ENV = "MINDROOM_SCRIPT_SOURCE_DIGEST"
SNAPSHOT_ROOT_ENV = "MINDROOM_SCRIPT_SNAPSHOT_ROOT"
TOKEN_PATH_ENV = "MINDROOM_SCRIPT_TOKEN_PATH"  # noqa: S105 - this names a path, not a token.
WORKSPACE_ROOT_ENV = "MINDROOM_SCRIPT_WORKSPACE_ROOT"
# What the shim does with the validated source: `script` runs it as `__main__`, `workflow` hands it to the workflow SDK.
ENTRY_ENV = "MINDROOM_SCRIPT_ENTRY"
MAX_SOURCE_BYTES = 128 * 1024
MAX_SCRIPT_TOOL_REQUEST_BYTES = 64 * 1024
MAX_TOKEN_BYTES = 4096
SOURCE_FILE_NAME = "source.py"
CAPABILITY_FILE_NAME = "capability"
# An optional snapshot marker, not a wire field: older workers reject unknown fields in launch requests.
FRESH_ATTEMPT_FILE_NAME = "fresh-attempt"
WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE = 2
WORKFLOW_SUPERSEDED_EXIT_CODE = 3
WORKFLOW_FINISH_ACK_LOST_EXIT_CODE = 4
# A capable SDK's first revision; older SDKs send no continuation at all.
WORKFLOW_INITIAL_CONTINUATION = "initial"


def snapshot_dir(run_id: str) -> Path:
    """Return the workspace-relative directory holding one run's launch snapshot."""
    return Path(".mindroom") / "script-runs" / run_id


def digest_arguments(arguments: dict[str, object], *, structured_shell: bool = False) -> str:
    """Hash the JSON-wire arguments and any opt-in to a structured shell result."""
    encoded = json.dumps(
        arguments,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    # Keep the digest identical for existing calls; structured shell calls occupy a separate domain.
    return hashlib.sha256(b"structured-shell\0" + encoded if structured_shell else encoded).hexdigest()

"""Workflow run receipt, continuation, and local storage conventions."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths

__all__ = [
    "JOB_ACKNOWLEDGED_BY_KEY",
    "WORKFLOW_INITIAL_CONTINUATION",
    "WORKFLOW_PEER_ACK_SEQS",
    "WORKFLOW_PEER_CONTINUED",
    "WORKFLOW_PEER_CONTINUED_ANSWER",
    "WORKFLOW_RECEIPT_PREFIX",
    "WORKFLOW_SCOPE_RECEIPT_PREFIX",
    "workflow_agent_scratch_dir",
    "workflow_runs_dir",
]

WORKFLOW_RECEIPT_PREFIX = "wf:"
WORKFLOW_SCOPE_RECEIPT_PREFIX = "workflow:"
JOB_ACKNOWLEDGED_BY_KEY = "acknowledged_by_run"
WORKFLOW_PEER_ACK_SEQS = "workflow_peer_ack_seqs"
WORKFLOW_PEER_CONTINUED = "workflow_peer_continued"
WORKFLOW_PEER_CONTINUED_ANSWER = "workflow_peer_continued_answer"


# A capable SDK's first revision; older SDKs send no continuation at all.
WORKFLOW_INITIAL_CONTINUATION = "initial"


def workflow_runs_dir(runtime_paths: RuntimePaths) -> Path:
    """Return the primary's local workflow state directory, even when its database is remote."""
    assert runtime_paths.control_state_root is not None
    return runtime_paths.control_state_root / "workflow_runs"


def workflow_agent_scratch_dir(directory: Path, run_id: str) -> Path:
    """Return the directory of agent scratch paths kept until this workflow run is pruned."""
    return directory / "agent-scratch" / hashlib.sha256(run_id.encode()).hexdigest()

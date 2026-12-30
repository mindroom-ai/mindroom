"""Shared fixtures for Google toolkit tests: runtime paths, a worker target, credentials, and a fake API request."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from google.oauth2.credentials import Credentials as GoogleOAuthCredentials

from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, resolve_worker_target

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget


def runtime_paths(tmp_path: Path, extra_env: dict[str, str] | None = None) -> RuntimePaths:
    """Return runtime paths with a public callback origin."""
    return resolve_runtime_paths(
        storage_path=tmp_path / "mindroom_data",
        process_env={
            "MINDROOM_PUBLIC_URL": "https://mindroom.example.test",
            **(extra_env or {}),
        },
    )


def worker_target() -> ResolvedWorkerTarget:
    """Return the target of an agent that Alice drives in a Matrix room."""
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="general",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id=None,
    )
    return resolve_worker_target("user_agent", "general", execution_identity=identity)


def valid_credentials(scope: str) -> GoogleOAuthCredentials:
    """Return unexpired credentials that hold one scope."""
    return GoogleOAuthCredentials(
        token="valid-access-token",  # noqa: S106
        refresh_token="valid-refresh-token",  # noqa: S106
        token_uri="https://oauth2.googleapis.com/token",  # noqa: S106
        client_id="client-id",
        client_secret="client-secret",  # noqa: S106
        scopes=(scope,),
        # google-auth compares the expiry with a naive UTC time.
        expiry=datetime(2100, 1, 1),  # noqa: DTZ001
    )


class FakeGoogleRequest:
    """A Google API request that returns a response or raises an error when executed."""

    def __init__(self, response: object, error: Exception | None = None) -> None:
        self._response = response
        self._error = error

    def execute(self) -> object:
        """Return the response, or raise the error if there is one."""
        if self._error is not None:
            raise self._error
        return self._response

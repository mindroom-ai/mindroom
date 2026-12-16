"""Build sandbox-runner execute calls and decode execute HTTP responses for tests."""

from __future__ import annotations

import json
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from mindroom.api import sandbox_runner
from mindroom.tool_system.plugins import refresh_plugins
from mindroom.tool_system.worker_routing import parse_tool_execution_identity_payload
from mindroom.workers.protocol import WORKER_PROTOCOL_VERSION, ExecuteRequest, WorkerFailure

if TYPE_CHECKING:
    import httpx

    from mindroom.api.sandbox_worker_prep import PreparedWorkerRequest
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths


def execute_response_json(response: httpx.Response) -> dict[str, Any]:
    """Return an execute result after any NDJSON stream frames, or a plain JSON error response."""
    media_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/x-ndjson":
        payload = response.json()
        assert isinstance(payload, dict), payload
        return payload

    def is_intermediate(frame: dict[str, Any]) -> bool:
        return "progress" in frame or "t" in frame or frame.get("keepalive") is True

    # Match the worker proxy's byte framing; Unicode line separators may be part of a JSON string.
    frames = [json.loads(line) for line in response.content.split(b"\n") if line]
    assert frames, "Expected an execute result frame, got an empty stream"
    *preceding, result = frames
    for frame in preceding:
        assert isinstance(frame, dict), f"Expected an intermediate execute object, got: {frame!r}"
        assert is_intermediate(frame), f"Unexpected intermediate execute frame: {frame!r}"
    assert isinstance(result, dict), f"Expected an execute result object, got: {result!r}"
    assert not is_intermediate(result), f"Expected a final execute result frame, got: {result!r}"
    return result


def execute_call(
    runtime_paths: RuntimePaths,
    config: Config | None = None,
    *,
    prepared_worker: PreparedWorkerRequest | None = None,
    credential_overrides: dict[str, Any] | None = None,
    runner_token: str | None = None,
    **fields: Any,  # noqa: ANN401
) -> sandbox_runner._ExecuteCall:
    """Return one execute call whose route is prepared like the endpoint's, or bound to ``prepared_worker``."""
    # Every runner runs in runner mode, as its startup sets it.
    runtime_paths = replace(
        runtime_paths,
        process_env=MappingProxyType({**runtime_paths.process_env, "MINDROOM_SANDBOX_RUNNER_MODE": "true"}),
    )
    config = config if config is not None else sandbox_runner._runtime_config_or_empty(runtime_paths)
    request = ExecuteRequest(protocol=WORKER_PROTOCOL_VERSION, **fields)
    if prepared_worker is None:
        route = sandbox_runner._prepare_route_with_config(
            request,
            runtime_paths=runtime_paths,
            config=config,
            runner_token=runner_token,
        )
        assert not isinstance(route, WorkerFailure), route
    else:
        route = sandbox_runner._PreparedRoute(
            runtime_paths=runtime_paths,
            config=config,
            worker_key=prepared_worker.handle.worker_key,
            identity=(
                parse_tool_execution_identity_payload(request.execution_identity)
                if request.execution_identity is not None
                else None
            ),
            worker=prepared_worker,
            workspace=prepared_worker.base_dir,
        )
    return sandbox_runner._ExecuteCall(
        request=request,
        route=route,
        tools=refresh_plugins(route.config, route.runtime_paths).tools,
        credential_overrides=credential_overrides or {},
    )

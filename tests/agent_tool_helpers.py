"""Find and run the tool functions an agent build offers, and single calls through the tool-call policy."""

from __future__ import annotations

import asyncio
import inspect
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from mindroom.config.main import Config
from mindroom.constants import resolve_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.hooks.context import HookBindings
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_system import authoring, progress
from mindroom.tool_system.invocation import ToolCall, ToolCallContext, execute_tool_call
from mindroom.tool_system.tool_function import ToolFunction, ToolGate
from mindroom.tool_system.tool_hooks import build_tool_hook_middleware
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.tools import apify

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from mindroom.agent_loop.build import AgentBuild
    from mindroom.constants import RuntimePaths
    from mindroom.hooks.registry import HookRegistry
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.invocation import ToolMiddleware
    from mindroom.tool_system.tool_function import ToolOutcome

# Paths for a policy whose test writes nothing: its calls log no requests and its hooks read no state root.
_UNWRITTEN_RUNTIME_PATHS = resolve_runtime_paths(
    config_path=Path("/nonexistent/mindroom-test/config.yaml"),
    process_env={},
)


@contextmanager
def pause_final_progress(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], Awaitable[None]]]:
    """Pause a real off-loop scan and wait until its caller seals the slot for final draining."""
    loop = asyncio.get_running_loop()
    scanning, sealed = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    seal = progress.LatestProgress.seal

    def block_scan(text: str, *, limit: int) -> str:
        loop.call_soon_threadsafe(scanning.set)
        assert release.wait(timeout=10)
        return text[-limit:]

    def note_seal(slot: progress.LatestProgress) -> None:
        seal(slot)
        sealed.set()

    async def wait_for_drain() -> None:
        async with asyncio.timeout(5):
            await sealed.wait()
            await scanning.wait()

    with monkeypatch.context() as patch:
        patch.setattr(progress, "shown_progress", block_scan)
        patch.setattr(progress.LatestProgress, "seal", note_seal)
        try:
            yield wait_for_drain
        finally:
            release.set()


class UnansweredCallTools(authoring.Toolkit):
    """A toolkit whose ``unanswered`` functions pause for the delegation driver without being delegation functions.

    No toolkit MindRoom accepts offers a call nothing answers, so a test reaches a run paused on one this way.
    """

    unanswered: ClassVar[frozenset[str]] = frozenset()

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Give each unanswered function the delegation gate."""
        return replace(function, gate=ToolGate.DELEGATION) if function.name in self.unanswered else function


def toolkit_offers(toolkit: Toolkit, name: str) -> ToolFunction:
    """Return the function of ``name`` ``toolkit`` offers, as an agent's run offers it."""
    function = toolkit_function(toolkit, name)
    if function is None:
        pytest.fail(f"The toolkit does not offer {name}")
    return function


def blocking_entrypoint(toolkit: Toolkit, name: str) -> Callable[..., Any]:
    """Return the entrypoint ``toolkit`` offers for ``name`` as a blocking call, which runs an async one to its end."""
    entrypoint = toolkit_offers(toolkit, name).entrypoint

    def call(*args: object, **kwargs: object) -> object:
        result = entrypoint(*args, **kwargs)
        return asyncio.run(result) if inspect.iscoroutine(result) else result

    return call


def offered_function(build: AgentBuild, name: str) -> ToolFunction:
    """Return the function of ``name`` a run of ``build`` offers the model."""
    function = build.spec.functions.get(name)
    if function is None:
        pytest.fail(f"The agent does not offer {name}")
    return function


async def call_entrypoint(function: ToolFunction, **arguments: Any) -> object:  # noqa: ANN401
    """Call a function's entrypoint directly, without the framework arguments or middleware of a loop call."""
    result = function.entrypoint(**arguments)
    return await result if inspect.isawaitable(result) else result


async def run_offered(
    build: AgentBuild,
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    context: ToolCallContext | None = None,
) -> ToolOutcome:
    """Run one call of an offered function through the build's tool middleware, as a reply runs it."""
    return await execute_tool_call(
        offered_function(build, name),
        arguments or {},
        context or ToolCallContext(run_id="run", session_id="session", user_id=None),
        middleware=agent_tool_middleware(build),
    )


def source_toolkit(function: ToolFunction) -> object:
    """Return the toolkit object whose bound method an adapted function finally calls."""
    source = inspect.unwrap(function.entrypoint)
    owner = getattr(source, "__self__", None)
    if owner is None:
        pytest.fail(f"{function.name} does not call a toolkit method")
    return owner


def detached_policy(
    hook_registry: HookRegistry,
    *,
    config: Config | None = None,
    runtime_paths: RuntimePaths | None = None,
    **policy: Any,  # noqa: ANN401 - forwarded to build_tool_hook_middleware
) -> ToolMiddleware:
    """Return the tool-call policy a runner without a Matrix conversation builds around ``hook_registry``'s hooks.

    ``config`` and ``runtime_paths`` default to an empty config and paths nothing is written under; a call inside a
    test's conversation uses that conversation's instead. ``policy`` names the origin and approval gate a test sets.
    """
    return build_tool_hook_middleware(
        HookBindings(registry=hook_registry),
        config if config is not None else Config(),
        runtime_paths if runtime_paths is not None else _UNWRITTEN_RUNTIME_PATHS,
        **policy,
    )


def tool_policy(
    hook_registry: HookRegistry,
    **policy: Any,  # noqa: ANN401 - forwarded to detached_policy
) -> Callable[[str, Callable[..., Awaitable[object]], dict[str, Any]], Awaitable[object]]:
    """Return the tool-call policy as a call around a named async function and its keyword arguments.

    The policy is ``detached_policy``'s, run on its own outside any loop or run, as the current identity.
    """
    middleware = detached_policy(hook_registry, **policy)

    async def call(name: str, func: Callable[..., Awaitable[object]], arguments: dict[str, Any]) -> object:
        function = ToolFunction(name=name, description=None, parameters={}, entrypoint=func)
        context = ToolCallContext(run_id="run", session_id="session", user_id=None)
        return await middleware(
            ToolCall(function=function, arguments=arguments, context=context),
            lambda forwarded: func(**forwarded),
        )

    return call


def offline_apify(
    monkeypatch: pytest.MonkeyPatch,
    paths: RuntimePaths,
    **settings: object,
) -> tuple[list[str], list[tuple[str, object]]]:
    """Stub Apify's client boundary, leaving its registration, schema and tool execution real."""
    builds: list[str] = []
    effects: list[tuple[str, object]] = []
    build = {"actorDefinition": {"input": {"properties": {"query": {"type": "string"}}, "required": ["query"]}}}

    def actor(actor_id: str) -> SimpleNamespace:
        def get() -> dict[str, str]:
            builds.append(actor_id)
            return {"id": actor_id}

        def call(*, run_input: object) -> dict[str, str]:
            effects.append((actor_id, run_input))
            return {"id": "actor-run"}

        return SimpleNamespace(
            get=get,
            call=call,
            default_build=lambda: SimpleNamespace(get=lambda: build),
        )

    def client(_token: str) -> SimpleNamespace:
        dataset = SimpleNamespace(list_items=lambda *, clean: SimpleNamespace(items=[{"ok": clean}]))
        return SimpleNamespace(
            http_client=SimpleNamespace(),
            actor=actor,
            run=lambda **_: SimpleNamespace(dataset=lambda: dataset),
        )

    get_runtime_credentials_manager(paths).save_credentials("apify", {"apify_api_token": "offline", **settings})
    monkeypatch.setattr(apify, "_require_apify", lambda: client)
    return builds, effects

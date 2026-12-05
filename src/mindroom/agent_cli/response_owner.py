"""Create an attempt's tool catalog, and bind the response's CLI owner and grant to it once prepared."""

from __future__ import annotations

import time
from dataclasses import replace
from difflib import get_close_matches
from functools import partial
from typing import TYPE_CHECKING, TypedDict

from mindroom.agent_cli.session import (
    MAX_CLI_GRANT_LIFETIME_NS,
    CliCatalogReloadedError,
    CliOperationError,
    cli_turn_owner,
    headless_agent_cli_endpoint,
)
from mindroom.agent_cli.shell_access import agent_cli_shell_env, minimal_shell_problems
from mindroom.agent_cli.turn import LiveTurnTools
from mindroom.approval.tool_owners import authorize_prepared_tool_call, check_prepared_catalog_authority
from mindroom.tool_jobs.execution import agent_tool_middleware
from mindroom.tool_system.agent_tool_calls import PreparedAgentToolCatalog, UnknownToolkitError
from mindroom.tool_system.tool_access import ToolKey

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from mindroom.agent_cli.lifetime import CliTurnLifetime
    from mindroom.agent_loop.build import AgentBuild
    from mindroom.agent_loop.spec import RunContext
    from mindroom.delegation.state import ChildResponseRunner
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.llm.runs import RunRecord
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.run_storage import RunStorage
    from mindroom.tool_system.agent_tool_calls import HeadlessToolAuthority, PreparedAgentToolBinding
    from mindroom.tool_system.output_files import ToolOutputFilePolicy
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.skills import SkillsToolkit
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget

__all__ = ["bind_response_owner", "tool_catalog"]

_RELOADED = (
    "This MindRoom call did not run: the configuration was reloaded after this turn's tools were built. "
    "A new turn's calls run under the reloaded configuration."
)


class _ShellEndpointOptions(TypedDict, total=False):
    headless_base_url: str


def tool_catalog(
    build: AgentBuild,
    *,
    run: RunContext,
    authority: ToolRuntimeContext | HeadlessToolAuthority,
    storage: RunStorage,
    record: RunRecord | None = None,
) -> PreparedAgentToolCatalog:
    """Return an empty catalog for ``build``'s tools in run ``run``, under the build's tool-call policy and call limit.

    ``record`` is the stored run an approval recovery continues.
    In minimal mode the batch checkpoint sets it for a live turn.
    The authority must be the build's agent's, since the catalog's generated functions run under it.
    """
    catalog = PreparedAgentToolCatalog(
        run=run,
        authority=authority,
        store=storage.store,
        middleware=agent_tool_middleware(build),
        max_tool_calls_per_turn=build.spec.max_tool_calls_per_turn,
        record=record,
    )
    if catalog.agent_name != build.spec.id:
        msg = f"A tool catalog for agent {build.spec.id!r} needs its runtime context, not {catalog.agent_name!r}'s"
        raise ValueError(msg)
    return catalog


async def _toolkit_suggestion(
    catalog: PreparedAgentToolCatalog,
    name: str,
    expected_target: ResolvedWorkerTarget,
) -> str | None:
    # Only a prepared function can be checked live. A typo must never materialize a deferred toolkit.
    authorized: set[str] = set()
    for binding in catalog.bindings():
        if binding.key.toolkit in authorized:
            continue
        try:
            await authorize_prepared_tool_call(binding, expected_worker_target=expected_target)
        except (PermissionError, RuntimeError):
            continue
        authorized.add(binding.key.toolkit)
    if (prefixed := f"mcp_{name}") in authorized:
        return prefixed
    return next(iter(get_close_matches(name, sorted(authorized), n=1)), None)


def _check_catalog_authority(
    catalog: PreparedAgentToolCatalog,
    key: ToolKey | str,
    *,
    on_reload: Callable[[], None] | None,
) -> None:
    try:
        check_prepared_catalog_authority(catalog, key=key)
    except PermissionError as exc:
        if on_reload is not None:
            on_reload()
        raise CliCatalogReloadedError(_RELOADED) from exc


def _read_skill_file(
    owner: LiveTurnTools,
    name: str,
    path: str,
    *,
    skills: SkillsToolkit,
    reload_ends_run: bool,
) -> str | None:
    # Unlike materialized context documents, this does fresh I/O under the skill reader's authority.
    _check_catalog_authority(
        owner.catalog,
        ToolKey("agent", "skill"),
        on_reload=owner.end_run_for_reload if reload_ends_run else None,
    )
    try:
        return skills.read_context_file(name, path)
    except ValueError as exc:
        raise CliOperationError(str(exc)) from exc


def _build_cli_authorizer(
    expected_target: ResolvedWorkerTarget,
    *,
    reload_ends_run: bool,
) -> Callable[[LiveTurnTools, ToolKey | str, dict[str, object]], Awaitable[None]]:
    bindings: dict[tuple[int, ToolKey], PreparedAgentToolBinding] = {}

    async def authorize(owner: LiveTurnTools, key: ToolKey | str, _arguments: dict[str, object]) -> None:
        current = owner.catalog
        check_authority = partial(
            _check_catalog_authority,
            current,
            on_reload=owner.end_run_for_reload if reload_ends_run else None,
        )

        if isinstance(key, str) and (prepared := current.prepared_single_key(key)) is not None:
            key = prepared
        # Before binding, so a refused catalog builds no deferred toolkit.
        check_authority(key)
        binding = None if isinstance(key, str) else bindings.get((id(current), key))
        if binding is None:
            try:
                binding = await current.bind(key, check_current=lambda: check_authority(key))
            except UnknownToolkitError as exc:
                if suggestion := await _toolkit_suggestion(current, exc.toolkit, expected_target):
                    raise UnknownToolkitError(exc.toolkit, suggestion=suggestion) from None
                raise
            bindings[(id(current), binding.key)] = binding
        # Again after the bind's awaits, so the same check in the call below, which runs first, never refuses.
        check_authority(binding.key)
        await authorize_prepared_tool_call(binding, expected_worker_target=expected_target)

    return authorize


def bind_response_owner(
    catalog: PreparedAgentToolCatalog,
    *,
    lifetime: CliTurnLifetime,
    response_context: ResponseTurnContext,
    context_documents: Mapping[str, str],
    output_file_policy: ToolOutputFilePolicy | None,
    delegation_depth: int,
    refresh_scheduler: KnowledgeRefreshScheduler | None,
    reload_ends_run: bool,
    sandbox_only: bool = False,
    skills: SkillsToolkit | None = None,
    run_child: ChildResponseRunner | None = None,
) -> LiveTurnTools:
    """Register the response's owner and grant on its first attempt, or rebind its catalog after a rebuild.

    The owner runs as the catalog's tool runtime, for the catalog's run. A config reload that changes what the
    catalog was built from refuses its calls; with ``reload_ends_run``, a minimal turn's, the first refusal also stops
    the run after its batch, since no later call of the turn could run. With ``sandbox_only``, no CLI token is
    minted and no registry entry is created: Bash runs purely inside the isolated sandbox pod.
    """
    runtime = catalog.runtime_context
    detached = catalog.detached_authority
    endpoint = headless_agent_cli_endpoint(detached.execution_identity) if detached is not None else None
    shell_options: _ShellEndpointOptions = {"headless_base_url": endpoint.base_url} if endpoint is not None else {}
    registry = endpoint.registry if endpoint is not None else None
    if runtime is not None and runtime.orchestrator is not None:
        registry = runtime.orchestrator.agent_cli_registry
    if not sandbox_only and registry is None:
        msg = "Minimal Bash requires an active managed response owner"
        raise RuntimeError(msg)
    read_skill_file = (
        None if skills is None else partial(_read_skill_file, skills=skills, reload_ends_run=reload_ends_run)
    )
    if (existing := lifetime.owner) is not None:
        existing.bind_catalog(catalog, context=context_documents, read_skill_file=read_skill_file)
        return existing
    expected_target = catalog.worker_target()
    if not sandbox_only and (
        problems := minimal_shell_problems(
            catalog.config,
            catalog.runtime_paths,
            catalog.agent_name,
            worker_target=expected_target,
            **shell_options,
        )
    ):
        # Check that Bash can reach MindRoom before any grant exists.
        raise RuntimeError(" ".join(problems))
    if sandbox_only and (expected_target.placement is None or expected_target.placement.sandbox is None):
        msg = "Sandboxed minimal subagent requires an active sandbox placement"
        raise RuntimeError(msg)
    authorize = _build_cli_authorizer(
        expected_target,
        reload_ends_run=reload_ends_run,
    )

    new_owner = LiveTurnTools(
        cli_turn_owner(
            runtime,
            replace(response_context, run_id=catalog.run.run_id),
            detached=detached,
        ),
        catalog=catalog,
        authorize=authorize,
        context=context_documents,
        output_file_policy=output_file_policy,
        delegation_depth=delegation_depth,
        refresh_scheduler=refresh_scheduler,
        sandbox_only=sandbox_only,
        read_skill_file=read_skill_file,
        run_child=run_child,
    )
    if sandbox_only:
        lifetime.register(new_owner, None)
        return new_owner
    assert registry is not None
    lifetime.register(new_owner, registry)
    now = time.time_ns()
    lifetime.grant_expires_at_ns = now + MAX_CLI_GRANT_LIFETIME_NS
    grant = new_owner.issue(now_ns=now, expires_at_ns=lifetime.grant_expires_at_ns)
    new_owner.shell_env = agent_cli_shell_env(
        catalog.config,
        catalog.runtime_paths,
        catalog.agent_name,
        grant.raw_token,
        **shell_options,
    )
    return new_owner

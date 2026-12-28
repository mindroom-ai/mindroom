"""Agent delegation tools for MindRoom agents.

Allows an agent to start configured subagents and continue their sessions.
Each turn runs independently and returns its response as the tool result.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mindroom.agent_cli.minimal_mode_preflight import minimal_subagent_candidates
from mindroom.agent_descriptions import describe_agent
from mindroom.config.model_policy import ModelPolicyError
from mindroom.config.worker_backend import scratch_workers_enabled
from mindroom.custom_tools._model_catalog import format_model_catalog
from mindroom.delegation.cost import receive_subagent_cost
from mindroom.delegation.direct import run_direct_child_turn
from mindroom.delegation.fork_policy import SessionForkError
from mindroom.delegation.forking import seed_fork_child
from mindroom.delegation.lifecycle import (
    authorize_delegation,
    budget_for_child_admission,
    child_tool_result,
    delegation_cost_limit,
    prepare_child_turn,
)
from mindroom.delegation.personas import list_profiles, render_profile_listing
from mindroom.delegation.policy import check_child_dispatch_policy, check_dispatch_policy, delegation_route_destination
from mindroom.delegation.sessions import SubagentSessionError, load_subagent, resolve_subagent_id
from mindroom.delegation.state import CONTINUE_SUBAGENT, RUN_SUBAGENT, STEER_SUBAGENT
from mindroom.delegation.steering import (
    MAX_PENDING_STEERS,
    MAX_STEERING_CHARS,
    MAX_TOTAL_STEERS_PER_TURN,
    STEERING_UNAVAILABLE,
    SteeringChannel,
    SteeringReceipt,
    find_owned_steering_channel,
)
from mindroom.delegation.storage import delegation_storage_matches
from mindroom.delegation.targets import lookup_follow_up_target, minimal_mode_refusal, resolve_run_subagent_target
from mindroom.delegation.workers import (
    dedicated_worker_refusal,
    local_sandbox_eligible,
    resource_profiles_available,
    sandbox_workers_available,
    validate_sandbox_target,
)
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import ManagedJobToolkit
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.context_scope import current_budget_monitor, current_tool_call, get_tool_runtime_context
from mindroom.tool_system.output_files import (
    ToolOutputFileHandled,
    active_tool_output_file_request,
    saved_output_envelope,
)
from mindroom.tool_system.runtime_context import current_execution_identity, live_plugins
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.tool_schema import closed_parameters
from mindroom.workers.models import ScriptResourceProfileName  # noqa: TC001 - the tool schema reads it at runtime.

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.forking import SubagentForkCut
    from mindroom.delegation.state import DelegationChild, DelegationExecutor, SubagentPersona
    from mindroom.delegation.targets import DelegationTarget
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.tool_jobs.runtime import JobSpec, ToolJobRuntime
    from mindroom.tool_system.tool_function import ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["DelegateTools"]


def _steering_receipt(channel: SteeringChannel, outcome: object) -> str | None:
    """Return what a queued steering note hands its caller, or why the mailbox would not take it.

    None means the turn is closing, so the caller falls through to its finished-child path.
    """
    if isinstance(outcome, SteeringReceipt):
        receipt = {"status": "queued", **asdict(outcome)}
        if outcome.child_status == "awaiting_approval":
            receipt["note"] = (
                'Delivered when the child resumes after approval. Use job(action="cancel") to abort instead.'
            )
        return json.dumps(receipt)
    if outcome == "full":
        return (
            f"Cannot steer: subagent {channel.subagent_id} already has {MAX_PENDING_STEERS} pending steering messages."
        )
    if outcome == "limit":
        return (
            f"Cannot steer: subagent {channel.subagent_id} reached the limit of "
            f"{MAX_TOTAL_STEERS_PER_TURN} steering messages for this turn."
        )
    return None


class DelegateTools(Toolkit, ManagedJobToolkit):
    """Tools that let an agent run configured agents as fresh subagents."""

    def __init__(
        self,
        agent_name: str,
        runtime_paths: RuntimePaths,
        config: Config,
        workspace_root: Path,
        execution_identity: ToolExecutionIdentity | None = None,
        delegation_depth: int = 0,
        refresh_scheduler: KnowledgeRefreshScheduler | None = None,
        persona: SubagentPersona | None = None,
        calls_as_jobs: bool = False,
        delegation_executor: DelegationExecutor | None = None,
    ) -> None:
        self._agent_name = agent_name
        self._delegate_to = config.get_agent(agent_name).delegate_to
        self._runtime_paths = runtime_paths
        self._config = config
        self._execution_identity = execution_identity
        self._delegation_depth = delegation_depth
        # Whether the agent's build lets these calls become jobs.
        self._calls_as_jobs = calls_as_jobs
        self._delegation_executor = delegation_executor
        self._refresh_scheduler = refresh_scheduler
        self._minimal_targets = minimal_subagent_candidates(
            config,
            runtime_paths,
            self._delegate_to,
            execution_identity,
        )
        self._workspace_root = workspace_root
        # An authored subagent's own tools, skills, and knowledge bases cap the copies it authors, on every channel.
        self._persona = persona
        # A caller that may run itself may also author that copy's prompt, tools, skills, knowledge, or profile.
        self._authoring = agent_name in self._delegate_to
        # Whether this caller may run a child in a worker of its own, and size that worker.
        self._dedicated_workers = (
            dedicated_worker_refusal(agent_name, config, runtime_paths, resource_profile=None) is None
        )
        self._resource_profiles = self._dedicated_workers and resource_profiles_available(runtime_paths)
        self._scratch_workers = scratch_workers_enabled(runtime_paths)
        self._local_sandbox = local_sandbox_eligible(agent_name, config, runtime_paths, execution_identity, persona)
        self._sandbox_workers = sandbox_workers_available(agent_name, config, runtime_paths)
        self._minimal_sandbox = (
            self._sandbox_workers and execution_identity is not None and execution_identity.channel == "matrix"
        )

        super().__init__(
            name="delegate",
            instructions=self._build_instructions(),
            tools=[
                self.run_subagent,
                self.continue_subagent,
                *([self.steer_subagent] if self._background_jobs_available() else ()),
            ],
        )

    def _offers_minimal(self) -> bool:
        return bool(self._minimal_targets or self._minimal_sandbox)

    def offered_function(self, function: ToolFunction) -> ToolFunction:  # noqa: C901 - offer all placement variants
        """Describe this caller's available run options and keep steering a plain immediate call."""
        if function.name == STEER_SUBAGENT:
            return replace(function, offer_background_after=False, offer_output_path=False)
        if function.name != RUN_SUBAGENT:
            return function
        kubernetes_mount = self._sandbox_workers and not self._scratch_workers
        hidden = {
            *(() if self._offers_minimal() else ("minimal",)),
            *(() if self._authoring else ("system_prompt", "tools", "skills", "knowledge", "profile")),
            *(() if self._dedicated_workers else ("dedicated_worker",)),
            *(() if self._resource_profiles else ("resource_profile",)),
            *(() if kubernetes_mount else ("sandbox",)),
            *(() if self._local_sandbox else ("network",)),
            *(() if self._local_sandbox or kubernetes_mount else ("mount_read_only", "mount_dir")),
        }
        description = self._build_run_subagent_description()
        properties = {name: value for name, value in function.parameters["properties"].items() if name not in hidden}
        if self._local_sandbox:
            properties["mount_dir"] = {**properties["mount_dir"], "description": "Mount in a shell-only self-copy."}
        if self._scratch_workers and "dedicated_worker" in properties:
            properties["dedicated_worker"] = {
                **properties["dedicated_worker"],
                "description": "Run the child in its own empty Kubernetes scratch. Supply inputs explicitly. "
                "Mounts are unavailable. Waits for startup; follow-ups reuse it until idle timeout.",
            }
        default = self._config.get_agent(self._agent_name).default_subagent_model
        catalog = format_model_catalog(
            self._config,
            self._agent_name,
            self._runtime_paths,
            execution_identity=self._execution_identity or current_execution_identity(),
            self_copy=self._authoring,
        )
        note = (
            f"Fresh self-copy default: {default} (unless the profile sets it)."
            if self._authoring and default is not None
            else ""
        )
        if additions := " ".join(filter(None, (catalog, note))):
            model = properties["model"]
            properties["model"] = {**model, "description": f"{model['description']} {additions}"}
        if "minimal" in properties:
            sandbox_option = "dedicated_worker=true" if self._scratch_workers else "sandbox=true"
            if self._minimal_targets:
                targets = (
                    "All targets"
                    if set(self._minimal_targets) == set(self._delegate_to)
                    else f"Supported targets: {', '.join(self._minimal_targets)}"
                )
                minimal_description = (
                    f"{targets}: short prompt + one Bash tool that discovers/calls tools on demand. "
                    "Use standard mode for approvals or full role/docs."
                )
                if self._minimal_sandbox:
                    minimal_description += f" {sandbox_option}: Bash-only sandbox."
            else:
                minimal_description = f"With {sandbox_option}: Bash-only sandbox."
            properties["minimal"] = {**properties["minimal"], "description": minimal_description}
        if self._authoring:
            profile = properties["profile"]
            minimal_override = " or minimal=true" if self._agent_name in self._minimal_targets else ""
            profile_description = f"{profile['description']} Explicit model{minimal_override} overrides."
            if listing := render_profile_listing(list_profiles(self._workspace_root)):
                profile_description += f"\nSaved profiles:\n{listing}"
            properties["profile"] = {**profile, "description": profile_description}
        # Models always name the run with a string; only a call without one, such as one stored before it, runs untitled.
        properties["title"] = {"type": "string", "description": properties["title"]["description"]}
        parameters = closed_parameters(self.run_subagent, {**function.parameters, "properties": properties})
        parameters["required"] = [*parameters["required"], "title"]
        literal = {"resource_profile", "mount_dir"} if self._scratch_workers else set()
        flags = ("dedicated_worker", "sandbox", "mount_read_only") if self._scratch_workers else ()
        if self._local_sandbox:
            literal.add("mount_dir")
            flags += ("network",)
        return replace(
            function,
            description=description,
            parameters=parameters,
            literal_arguments=function.literal_arguments | literal,
            strict_boolean_arguments=function.strict_boolean_arguments + flags,
        )

    def _build_instructions(self) -> str:
        """Build toolkit instructions listing available delegation targets."""
        # The caller's own entry never repeats its configured role, which an authored copy must not see.
        tools = live_plugins(self._config, self._runtime_paths).tools
        lines = [
            f"{target_name}\n  - Yourself, run as a fresh copy."
            if target_name == self._agent_name
            else describe_agent(target_name, self._config, tools)
            for target_name in self._delegate_to
        ]
        instructions = self._config.render_prompt(
            "DELEGATE_TOOLKIT_INSTRUCTIONS_TEMPLATE",
            agent_descriptions="\n\n".join(lines),
        )
        if self._background_jobs_available():
            instructions += "\n" + self._config.get_prompt("DELEGATE_BACKGROUND_JOB_INSTRUCTIONS")
            if self._delegation_depth:
                instructions += (
                    " Your subagents run only while your turn is active. A message from your caller, a blocker from "
                    'any subagent, or any unreported subagent ending can end a job(action="wait") call.'
                )
        return instructions

    def _background_jobs_available(self) -> bool:
        return (
            self._calls_as_jobs
            and self._execution_identity is not None
            and self._execution_identity.channel == "matrix"
            and get_background_runtime(self._runtime_paths) is not None
        )

    def _build_run_subagent_description(self) -> str:
        """Build the model-facing function description with this caller's allowlist."""
        available_targets = ", ".join(self._delegate_to)
        matrix = self._execution_identity is None or self._execution_identity.channel == "matrix"
        as_job = self._background_jobs_available()
        mode = "" if as_job else "Waits inline. "
        if matrix:
            mode = "No new Matrix thread. " if not mode else "Waits inline; no new Matrix thread. "
        if as_job:
            mode += "Subagents that run at the same time can message each other. "
        workspace = " except in dedicated scratch" if self._scratch_workers and self._dedicated_workers else ""
        return (
            f"New child; allowed: {available_targets}. "
            f"Keeps configured tools/workspace/memory{workspace}, not this conversation. "
            f"{mode}Returns answer, stable subagent ID and audit ref. Continue with continue_subagent. "
            + (
                "Matrix approvals pause the child."
                if as_job
                else "Tools needing approval are unavailable to the child."
            )
        )

    async def run_subagent(
        self,
        task: str,
        agent_name: str | None = None,
        model: str | None = None,
        minimal: bool | None = None,
        system_prompt: str | None = None,
        tools: list[str] | None = None,
        skills: list[str] | None = None,
        knowledge: list[str] | None = None,
        profile: str | None = None,
        dedicated_worker: bool | None = None,
        resource_profile: ScriptResourceProfileName | None = None,
        sandbox: bool | None = None,
        mount_dir: str | None = None,
        mount_read_only: bool | None = None,
        *,
        title: str | None = None,
        network: bool | None = None,
        max_cost_usd: float | None = None,
        fork_of: str | None = None,
        at_turn: int | None = None,
    ) -> str | ToolOutcome | ToolOutputFileHandled:
        """Run a fresh subagent and return its response.

        Args:
            task: Self-contained task with context, constraints, and expected output.
            agent_name: Target (omit/null for yourself if allowed).
            model: Model name or name@level override.
            minimal: Short prompt with on-demand tools.
            system_prompt: On a self-copy, replace your role/instructions.
            tools: Subset of your toolkits or toolkit.function entries (omit to keep all).
            skills: Subset of your skills (omit to keep all only if tools is also omitted).
            knowledge: Subset of your knowledge base IDs (omit to keep all only if tools is also omitted).
            profile: Saved subagents/<name>.md: YAML options, body = system_prompt. Excludes system_prompt/tools/skills/knowledge.
            dedicated_worker: Own worker, shared workspace but not installed packages. Waits for startup; follow-ups reuse it until idle timeout.
            resource_profile: Dedicated worker size: small, standard, or large (omit for default).
            sandbox: Isolated Kubernetes pod with shell/filesystem only; no credentials, memory, skills, knowledge,
                or workspace outside mount_dir. Implies dedicated_worker=true.
            mount_dir: Workspace-relative directory to mount (self-copy only; implies sandbox=true).
            mount_read_only: Read-only mount (requires mount_dir).
            title: 3-6 word title shown to observers.
            network: Allow public HTTP/HTTPS in a local directory sandbox (default true).
            max_cost_usd: Optional USD limit for this child turn, checked between model requests.
            fork_of: Settled subagent ID or prefix. Copies completed turns; keeps model, mode, and persona unless overridden.
            at_turn: Last completed turn to copy (1-based; omit for all).

        """
        return await self._run_direct(
            RUN_SUBAGENT,
            {
                "task": task,
                "title": title,
                "agent_name": agent_name,
                "model": model,
                "minimal": minimal,
                "system_prompt": system_prompt,
                "tools": tools,
                "skills": skills,
                "knowledge": knowledge,
                "profile": profile,
                "dedicated_worker": dedicated_worker,
                "resource_profile": resource_profile,
                "sandbox": sandbox,
                "mount_dir": mount_dir,
                "mount_read_only": mount_read_only,
                "network": network,
                "max_cost_usd": max_cost_usd,
                "fork_of": fork_of,
                "at_turn": at_turn,
            },
        )

    def _caller_identity(self) -> ToolExecutionIdentity:
        """Return who delegates: the running call's identity, for execution, ownership, and audit."""
        identity = current_execution_identity()
        if identity is None:
            msg = "Delegation requires a caller execution identity"
            raise RuntimeError(msg)
        return identity

    async def continue_subagent(
        self,
        subagent_id: str,
        message: str,
        model: str | None = None,
        max_cost_usd: float | None = None,
    ) -> str | ToolOutcome | ToolOutputFileHandled:
        """Send a follow-up to an existing subagent and wait for its answer.

        Reuses history, tools, workspace, and memory; `subagent_id` belongs to this caller and conversation and persists across restarts (wait for prior turn/approvals first; current permissions apply). Returns answer, same subagent ID, and new audit ref.

        Args:
            subagent_id: Subagent ID (or unique >=8-hex prefix) from run_subagent/continue_subagent.
            message: Follow-up instructions or question.
            model: Switch this child from this turn on (name or name@level, as in run_subagent).
            max_cost_usd: Optional USD limit for this turn and its descendants, checked between model requests.

        Returns:
            The child's answer, stable subagent ID, and this turn's audit reference, or an error.

        """
        return await self._run_direct(
            CONTINUE_SUBAGENT,
            {
                "subagent_id": subagent_id,
                "message": message,
                "model": model,
                "max_cost_usd": max_cost_usd,
            },
        )

    async def steer_subagent(self, subagent_id: str, message: str) -> str:
        """Queue context or redirection for a running subagent's next model step without cancelling or losing progress.

        Non-blocking. Requires an active subagent from this caller and conversation.

        Args:
            subagent_id: Subagent ID or a unique prefix of at least 8 lowercase hex characters.
            message: The update for the subagent.

        """
        message = message.strip()
        if not message:
            return "Cannot steer: message must not be empty."
        if len(message) > MAX_STEERING_CHARS:
            return f"Cannot steer: message exceeds {MAX_STEERING_CHARS} characters."
        owner = self._caller_identity()
        if not owner.session_id:
            return STEERING_UNAVAILABLE
        root = self._runtime_paths.storage_root
        match = find_owned_steering_channel(root, subagent_id, owner=owner, caller_depth=self._delegation_depth)
        if isinstance(match, tuple):
            return (
                f'Subagent ID prefix "{subagent_id}" matches several active subagents in this conversation: '
                f"{', '.join(match)}. Pass the full ID."
            )
        if match is not None and (receipt := await self._enqueue_steering(match, message)) is not None:
            return receipt
        return await self._finished_steering(
            match.subagent_id if match else subagent_id,
            owner,
            finishing=match is not None,
        )

    async def _enqueue_steering(self, channel: SteeringChannel, message: str) -> str | None:
        """Recheck live permissions and return a receipt or refusal; None means the turn is closing."""
        requested_model, resolved_model = channel.requested_model_name, channel.resolved_model_name
        auth = authorize_delegation(
            self._agent_name,
            channel.child_agent_name,
            message,
            config=self._config,
            runtime_paths=self._runtime_paths,
            execution_identity=self._execution_identity,
            depth=self._delegation_depth,
            saved_model=requested_model,
            grant=channel.grant,
        )
        if isinstance(auth, str):
            return auth
        if not delegation_storage_matches(auth, channel.storage_bindings):
            return "Subagent storage scope changed; cannot steer this subagent."
        if (rejection := channel.rejection()) is not None:
            return _steering_receipt(channel, rejection)
        snapshot = channel.dispatch_snapshot
        if (
            resolved_model is not None
            and snapshot is not None
            and snapshot.drifted(auth, resolved_model, self._runtime_paths)
        ):
            return f"Cannot steer: model `{resolved_model}` changed during this delegated turn."
        destination = delegation_route_destination(auth, resolved_model) if resolved_model is not None else None
        denial = await check_dispatch_policy(
            caller_name=self._agent_name,
            agent_name=channel.child_agent_name,
            task=message,
            config=auth,
            runtime_paths=self._runtime_paths,
            execution_identity=self._execution_identity,
            depth=self._delegation_depth,
            operation="steer",
            requested_model=requested_model,
            resolved_model=resolved_model,
            subagent_id=channel.subagent_id,
            session_id=channel.session_id,
            grant=channel.grant,
            has_persona_override=channel.has_persona_override,
            has_tool_override=channel.has_tool_override,
            dedicated_worker=channel.dedicated_worker,
            has_fork=channel.has_fork,
        )
        if denial is not None:
            return denial
        return _steering_receipt(
            channel,
            channel.enqueue(
                message,
                approved_requested_model=requested_model,
                approved_resolved_model=resolved_model,
                approved_destination=destination,
                caller_depth=self._delegation_depth,
            ),
        )

    async def _finished_steering(
        self,
        subagent_id: str,
        owner: ToolExecutionIdentity,
        *,
        finishing: bool = False,
    ) -> str:
        """Give follow-up guidance only for a retained child this caller owns."""
        try:
            resolved_id = await resolve_subagent_id(
                subagent_id,
                owner=owner,
                runtime_paths=self._runtime_paths,
                depth=self._delegation_depth,
                exclude_workflow=True,
            )
            child = await load_subagent(
                resolved_id,
                owner=owner,
                config=self._config,
                runtime_paths=self._runtime_paths,
                depth=self._delegation_depth,
                exclude_workflow=True,
            )
        except SubagentSessionError as error:
            return str(error) if error.hint or not error.unavailable else STEERING_UNAVAILABLE
        if not finishing and child.status in ("running", "paused"):
            return (
                f"Subagent {resolved_id} is {child.status} without an active steering channel. "
                "Wait for its current turn to end before sending a follow-up."
            )
        status = "finishing" if finishing else child.status
        return (
            f"Subagent {resolved_id} is no longer running (status: {status}). "
            'Collect its result with job(action="collect") or job(action="wait", ...), or send a follow-up with '
            f'continue_subagent(subagent_id="{resolved_id}", message=...).'
        )

    async def managed_job(
        self,
        function_name: str,
        arguments: dict[str, Any],
        *,
        job_id: str,
        runtime: ToolJobRuntime,
    ) -> JobSpec | str:
        """Prepare the child a managed call of ``function_name`` runs as ``runtime``'s job ``job_id``, or say why not.

        The child's turn starts only once the job is admitted; the job starts and settles the child it is known by.
        """
        executor = self._delegation_executor
        if executor is None or executor.build_job is None:
            msg = "Background delegation requires a delegation job builder"
            raise RuntimeError(msg)
        prepared = await self._prepare(function_name, arguments)
        if isinstance(prepared, str):
            return prepared
        child, config, parent_run_id, fork = prepared
        if function_name == CONTINUE_SUBAGENT:
            arguments = {**arguments, "subagent_id": child.subagent_id}
        if fork is not None:
            arguments = {**arguments, "fork_of": fork.source_subagent_id}
        return executor.build_job(
            child,
            job_id=job_id,
            runtime=runtime,
            owner=self._caller_identity(),
            parent_run_id=parent_run_id,
            tool_name=function_name,
            arguments=arguments,
            run_child=executor.run_child,
            config=config,
            runtime_paths=self._runtime_paths,
            refresh_scheduler=self._refresh_scheduler,
            fork=fork,
        )

    async def _target(self, function_name: str, arguments: Mapping[str, object]) -> DelegationTarget | str:
        """Resolve the child a call of ``function_name`` starts or continues, or return why it cannot."""
        if function_name == CONTINUE_SUBAGENT:
            follow_up = await lookup_follow_up_target(
                arguments,
                owner=self._caller_identity(),
                config=self._config,
                runtime_paths=self._runtime_paths,
                depth=self._delegation_depth,
            )
            if follow_up.target is not None:
                return follow_up.target
            assert follow_up.refusal is not None
            return follow_up.refusal
        return await resolve_run_subagent_target(
            arguments,
            caller_name=self._agent_name,
            owner=current_execution_identity(),
            config=self._config,
            runtime_paths=self._runtime_paths,
            depth=self._delegation_depth,
            workspace_root=lambda: self._workspace_root,
            cap=self._persona,
        )

    def _resolve_local_sandbox_mount(self, target: DelegationTarget) -> DelegationTarget | str:
        """Resolve a fresh local mount against the caller's workspace, or return why it failed."""
        sandbox = target.sandbox
        if sandbox is None or sandbox.network is None or target.previous_child is not None:
            return target
        try:
            mount = (self._workspace_root / Path(sandbox.mount_dir or "").expanduser()).resolve(strict=True)
        except (OSError, RuntimeError, ValueError) as exc:
            return f"Cannot resolve local sandbox mount_dir: {exc}"
        return replace(target, sandbox=replace(sandbox, mount_dir=str(mount)))

    async def _prepare(  # noqa: PLR0911
        self,
        function_name: str,
        arguments: Mapping[str, object],
    ) -> tuple[DelegationChild, Config, str | None, SubagentForkCut | None] | str:
        """Authorize and prepare the turn, including any history to copy before it starts."""
        budget, remaining, scope_key = budget_for_child_admission(self._config)
        if budget is not None and remaining <= 0:
            return budget.child_refusal(scope_key)
        try:
            max_cost_usd = delegation_cost_limit(arguments.get("max_cost_usd"), remaining_usd=remaining)
        except ValueError as exc:
            return str(exc)
        target = await self._target(function_name, arguments)
        if isinstance(target, str):
            return target
        config = authorize_delegation(
            self._agent_name,
            target.agent_name,
            target.task,
            config=self._config,
            runtime_paths=self._runtime_paths,
            execution_identity=self._execution_identity,
            depth=self._delegation_depth,
            model=target.model,
            saved_model=target.saved_model,
        )
        if isinstance(config, str):
            return config
        owner = self._caller_identity()
        effective_mode = target.previous_child.agent_mode if target.previous_child is not None else target.agent_mode
        minimal_refusal = minimal_mode_refusal(
            effective_mode,
            execution_identity=owner,
            runtime_context=get_tool_runtime_context(),
        )
        if minimal_refusal is not None:
            return minimal_refusal
        target = self._resolve_local_sandbox_mount(target)
        if isinstance(target, str):
            return target
        sandbox_refusal = validate_sandbox_target(
            caller_name=self._agent_name,
            target=target,
            previous_child=target.previous_child,
            owner=owner,
            config=config,
            runtime_paths=self._runtime_paths,
            delegation_depth=self._delegation_depth,
        )
        if sandbox_refusal is not None:
            return sandbox_refusal
        # The parent's run and tool call are the framework's, never the model's arguments.
        parent = current_tool_call()
        try:
            child = prepare_child_turn(
                self._agent_name,
                target.agent_name,
                target.task,
                owner=owner,
                config=config,
                runtime_paths=self._runtime_paths,
                depth=self._delegation_depth,
                budget_monitor=current_budget_monitor(),
                model=target.model,
                agent_mode=target.agent_mode,
                previous=target.previous_child,
                parent_tool_call_id=(parent.context.call_id or "") if parent is not None else "",
                title=target.title,
                persona=target.persona,
                dedicated_worker=target.dedicated_worker,
                worker_resource_profile=target.resource_profile,
                worker_sandbox=target.sandbox,
                max_cost_usd=max_cost_usd,
                fork=target.fork,
            )
        except ModelPolicyError as error:
            return str(error)
        denial = await check_child_dispatch_policy(
            child,
            task=target.task,
            config=config,
            runtime_paths=self._runtime_paths,
            execution_identity=owner,
            operation="continue" if target.previous_child is not None else "start",
        )
        if denial is not None:
            return denial
        return child, config, parent.context.run_id if parent is not None else None, target.fork

    async def _run_direct(
        self,
        function_name: str,
        arguments: Mapping[str, object],
    ) -> str | ToolOutcome | ToolOutputFileHandled:
        """Run one call's child inside this call, settled by the shared lifecycle owner."""
        prepared = await self._prepare(function_name, arguments)
        if isinstance(prepared, str):
            return ToolOutcome(content=prepared, is_error=True)
        executor = self._delegation_executor
        if executor is None:
            msg = "Direct delegation requires a child response runner"
            raise RuntimeError(msg)
        child, config, parent_run_id, fork = prepared
        try:
            if fork is not None:
                await seed_fork_child(child, fork, config, self._runtime_paths)
            result = await run_direct_child_turn(
                child,
                owner=self._caller_identity(),
                parent_run_id=parent_run_id,
                config=config,
                runtime_paths=self._runtime_paths,
                refresh_scheduler=self._refresh_scheduler,
                run_child=executor.run_child,
            )
        except (SessionForkError, SubagentSessionError) as error:
            return ToolOutcome(content=str(error), is_error=True)
        # The turn that made this call receives what the settled child cost.
        direct = child if self._delegation_depth else None
        receive_subagent_cost(child.delegation_id, child.cost_usd, unknown=child.cost_unknown, direct=direct)
        request = active_tool_output_file_request()
        # An inherited request belongs to the wrapper's tool, not an in-process call from another toolkit.
        if request is not None and request.tool_name != function_name:
            request = None
        formatted = await child_tool_result(
            child,
            result.text,
            result.receipt,
            failed=not result.completed,
            request=request,
            handoff=result.handoff,
        )
        value = (
            formatted
            if result.completed
            else ToolOutcome(
                content=formatted if isinstance(formatted, str) else json.dumps(formatted),
                is_error=True,
                saved_output=saved_output_envelope(formatted),
            )
        )
        return ToolOutputFileHandled(value) if request is not None or isinstance(value, dict) else value

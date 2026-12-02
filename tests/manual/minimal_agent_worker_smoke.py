"""Real Docker/CLI release workflow using fake credentials and a scripted model provider.

Run from the repository root with ``just test-minimal-agent-worker-smoke IMAGE DIR``
or ``uv run python -m tests.manual.minimal_agent_worker_smoke --image IMAGE --evidence-dir DIR``.
DIR must be persistent, outside temporary directories. Only containers with this
run's unique prefix are removed. No external provider or Matrix server is used.
"""

# ruff: noqa: ANN001, ANN202
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import os
import shlex
import socket
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import docker
import httpx
import pytest
import uvicorn
import yaml

from mindroom import ai
from mindroom.agent_cli.session import TurnToolRegistry
from mindroom.agent_modes import resolve_agent_mode
from mindroom.api.agent_cli import bind_agent_cli_registry
from mindroom.commands import mode_commands
from mindroom.config.agent import AgentConfig
from mindroom.config.plugin import PluginEntryConfig
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.logging_config import setup_logging
from mindroom.message_target import MessageTarget
from mindroom.response_turn import TurnSinks, apply_exact_approval_decisions
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.runtime_state import clear_api_server_address, set_api_server_address
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.workers.backends.docker import DockerWorkerBackend
from mindroom.workers.backends.docker_config import DOCKER_HOST_ALIAS
from mindroom.workers.runtime import bind_worker_launch_config_source, shutdown_primary_worker_manager
from tests.approval_continuation_helpers import answered_calls
from tests.conftest import bind_runtime_paths
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import PLUGIN, ScriptedProvider, offered_tools
from tests.test_agent_cli_authority import _runtime_context, _turn_context


def _call(toolkit, function, arguments):

    payload = shlex.quote(json.dumps(arguments))
    return (
        f"status=0; receipt=$(mindroom-agent tools call {toolkit} {function} --json {payload}) || status=$?; "
        'test "$status" -eq 0 -o "$status" -eq 3 || { printf "%s\\n" "$receipt"; exit 20; }; '
        'call_id=$(printf "%s" "$receipt" | jq -r .call_id); mindroom-agent calls wait "$call_id"'
    )


class CaptureAudit:
    """Retain and verify every normal-output sink, with explicit capture identities."""

    def __init__(self, directory, secrets) -> None:
        self.directory = directory
        self.secrets = secrets
        self.records = []
        self.errors = []
        self.responses = []
        self.child_responses = []
        self.expected_workers = set()

    def capture(self, kind, identity, payload) -> None:
        """Retain raw bytes for verification and sanitized artifacts for review."""
        raw = payload if isinstance(payload, bytes) else str(payload).encode()
        name = f"capture-{len(self.records):03d}-{kind}.txt"
        self.records.append({"kind": kind, "identity": identity, "artifact": name, "raw": raw})
        # Preserve failure evidence without copying any detected secret into it.
        safe = raw
        for secret in self.secrets:
            safe = safe.replace(secret.encode(), b"[REDACTED]")
        (self.directory / name).write_bytes(safe)

    def capture_primary(self, logs_dir) -> None:
        """Read complete primary files produced by normal setup_logging."""
        for path in sorted(logs_dir.glob("*.log")):
            self.capture("primary", str(path), path.read_bytes())

    def capture_response(self, mode, presentation, trace, *, entity_name="helper", child=False) -> None:
        """Keep every presentation and trace, including earlier minimal output."""
        identity = f"{entity_name}-response-{len(self.responses) + len(self.child_responses)}-{mode}"
        if child:
            self.child_responses.append(f"{entity_name}:{mode}")
        else:
            self.responses.append(mode)
        self.capture("presentation", identity, presentation)
        self.capture("trace", identity, json.dumps(trace, default=str))

    def manifest(self) -> list[dict]:
        """Identify captured sinks and their unmodified byte lengths/digests."""
        return [
            {
                **{key: value for key, value in record.items() if key != "raw"},
                "bytes": len(record["raw"]),
                "sha256": hashlib.sha256(record["raw"]).hexdigest(),
            }
            for record in self.records
        ]

    def verify(self) -> None:
        """Reject leaks, capture failures, or missing execution evidence."""
        if self.errors:
            message = "Smoke capture/cleanup failures"
            raise ExceptionGroup(message, self.errors)
        leaked = [
            f"{record['kind']}:{record['identity']}"
            for record in self.records
            if any(secret.encode() in record["raw"] for secret in self.secrets)
        ]
        assert not leaked, f"Secret detected in captured sinks: {leaked}"
        observed = {record["kind"] for record in self.records if record["raw"]}
        required = {"worker", "primary", "primary-console", "presentation", "trace", "provider", "history"}
        assert required <= observed, f"Missing captured execution sinks: {required - observed}"
        captured_workers = {
            record["identity"].split(":", 1)[0] for record in self.records if record["kind"] == "worker"
        }
        assert self.expected_workers, "Missing expected workflow workers"
        assert self.expected_workers <= captured_workers, "Missing expected workflow worker logs"
        assert self.responses == ["standard", "minimal", "standard", "standard"], self.responses
        assert self.child_responses == ["code:standard", "helper:minimal"], self.child_responses
        assert any(record["kind"] == "primary" and b"mindroom.ai" in record["raw"] for record in self.records), (
            "Missing actual primary response logging"
        )
        assert any(
            record["kind"] == "trace" and "minimal" in record["identity"] and b"bash" in record["raw"]
            for record in self.records
        ), "Missing actual minimal tool trace"


def capture_worker_before_removal(audit, container, remove) -> None:
    """Observe complete worker stdout/stderr before preserving original removal."""
    try:
        audit.capture("worker", container.id + ":" + container.name, container.logs(stdout=True, stderr=True))
    except Exception as exc:
        audit.errors.append(exc)
    finally:
        remove()


def cleanup_containers(client, prefix, audit) -> bool:
    """Attempt every owned container even if capture/removal of another fails."""
    try:
        containers = client.containers.list(all=True)
    except Exception as exc:
        audit.errors.append(exc)
        return False
    for container in containers:
        if not container.name.startswith(prefix):
            continue
        try:
            # Ordinary workers outlive their responses, so their logs are captured here.
            audit.capture("worker", container.id + ":" + container.name, container.logs())
        except Exception as exc:
            audit.errors.append(exc)
        finally:
            try:
                container.remove(force=True)
            except Exception as exc:
                audit.errors.append(exc)
    try:
        return not any(container.name.startswith(prefix) for container in client.containers.list(all=True))
    except Exception as exc:
        audit.errors.append(exc)
        return False


async def smoke(image, evidence_dir) -> None:  # noqa: C901, PLR0912, PLR0915 - explicit workflow cleanup
    """Run the real Docker worker parity workflow and retain its evidence."""
    evidence_dir = evidence_dir.resolve()
    if any(evidence_dir.is_relative_to(Path(root)) for root in ("/tmp", "/private/tmp")):  # noqa: S108 - reject temporary storage
        message = "Evidence directory must be persistent"
        raise ValueError(message)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"mindroom-parity-{uuid4().hex[:12]}"
    data = evidence_dir / prefix
    data.mkdir()
    client = docker.from_env()
    admin, provider_key, control = (f"fake-{name}-{uuid4().hex}" for name in ("admin", "provider", "control"))
    secret_values = [admin, provider_key, control]
    results = {"image": image, "prefix": prefix, "steps": [], "status": "failed"}
    audit = CaptureAudit(data, secret_values)
    failures = []
    runtime_logs = None
    runtime_output = io.StringIO()
    stream_capture = ExitStack()
    stream_capture.enter_context(redirect_stdout(runtime_output))
    stream_capture.enter_context(redirect_stderr(runtime_output))
    server = None
    serve = None
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    patch = pytest.MonkeyPatch()
    original_remove = DockerWorkerBackend._remove_container

    def remove_with_capture(backend, container):
        if container is not None and container.name.startswith(prefix):
            capture_worker_before_removal(audit, container, lambda: original_remove(backend, container))
        else:
            original_remove(backend, container)

    patch.setattr(DockerWorkerBackend, "_remove_container", remove_with_capture)
    # This run owns the applied config its workers launch from, until the worker manager has shut down.
    worker_launch_binding = ExitStack()
    try:
        primary_dir = data / "primary"
        primary_dir.mkdir()
        socket_path = primary_dir / "api.sock"
        previous = Path.cwd()
        os.chdir(primary_dir)
        try:
            sock.bind("api.sock")
        finally:
            os.chdir(previous)
        socket_path.chmod(0o666)
        primary_conf = primary_dir / "nginx.conf"
        primary_conf.write_text(
            "events {}\nhttp { access_log off; upstream api { server unix:/smoke/api.sock; } server { listen 8080; location / { proxy_pass http://api; } } }\n",
        )
        # Publish only on Docker's default host gateway, which host.docker.internal resolves to in workers.
        host_gateway = client.networks.get("bridge").attrs["IPAM"]["Config"][0]["Gateway"]
        primary = client.containers.run(
            "nginx:1.28-alpine",
            name=f"{prefix}-primary",
            detach=True,
            ports={"8080/tcp": (host_gateway, None)},
            volumes={
                str(primary_dir): {"bind": "/smoke", "mode": "ro"},
                str(primary_conf): {"bind": "/etc/nginx/nginx.conf", "mode": "ro"},
            },
        )
        primary.reload()
        host_port = int(primary.ports["8080/tcp"][0]["HostPort"])
        primary_url = f"http://{DOCKER_HOST_ALIAS}:{host_port}"
        set_api_server_address(host_gateway, host_port)
        plugin_dir = data / "plugin"
        plugin_dir.mkdir()
        (plugin_dir / "mindroom.plugin.json").write_text(
            json.dumps({"name": "parity", "tools_module": "tools.py", "skills": []}),
        )
        (plugin_dir / "tools.py").write_text(PLUGIN)
        runtime = _runtime_context(data)
        runtime = replace(
            runtime,
            target=MessageTarget.resolve(
                runtime.target.room_id,
                runtime.target.source_thread_id,
                runtime.target.reply_to_event_id,
            ),
        )
        paths = resolve_primary_runtime_paths(
            config_path=data / "config.yaml",
            storage_path=data / "state",
            process_env={
                "MINDROOM_API_KEY": admin,
                "MINDROOM_AGENT_CLI_PRIMARY_URL": primary_url,
                "MINDROOM_WORKER_BACKEND": "docker",
                "MINDROOM_SANDBOX_PROXY_TOKEN": control,
                "MINDROOM_DOCKER_WORKER_IMAGE": image,
                "MINDROOM_DOCKER_WORKER_NAME_PREFIX": prefix,
                "MINDROOM_DOCKER_WORKER_USER": f"{os.getuid()}:{os.getgid()}",
                "MINDROOM_DOCKER_WORKER_READY_TIMEOUT_SECONDS": "90",
            },
        )
        setup_logging(runtime_paths=paths)
        runtime_logs = paths.storage_root / "logs"
        config = runtime.config
        worker_launch_binding.enter_context(bind_worker_launch_config_source(lambda: config))

        config.plugins = [PluginEntryConfig(path=str(plugin_dir))]
        config.administrators = [runtime.requester_id]
        config.agents["helper"] = AgentConfig(
            display_name="Helper",
            tools=["shell", "file", "parity"],
            delegate_to=["code", "helper"],
            memory_backend="file",
        )
        config.agents["code"] = AgentConfig(display_name="Code", tools=[], memory_backend="file")
        bind_runtime_paths(config, paths)
        paths.config_path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
        persist_entity_accounts(config, paths)
        get_runtime_credentials_manager(paths).save_credentials("parity", {"api_key": provider_key})
        registry = TurnToolRegistry()
        approvals = []
        tokens = []

        async def approve(paused):
            assert paused.cli_call["toolkit"] == "parity"
            assert paused.cli_call["function"] == "approved"
            assert paused.cli_call["arguments"] == {"value": "exact value"}
            approvals.append(paused.cli_call["call_id"])
            token = registry._owners[0].shell_env.token
            # Minimal Bash runs in the agent's ordinary worker, the only one running yet.
            (worker,) = (
                container
                for container in client.containers.list(filters={"name": prefix})
                if container.name != f"{prefix}-primary"
            )
            audit.expected_workers.add(worker.id)
            assert all(secret not in json.dumps(worker.attrs) for secret in secret_values)
            scan = await asyncio.to_thread(
                worker.exec_run,
                [
                    "sh",
                    "-c",
                    "cat /proc/self/environ; find /app/worker /app/config-host -type f -exec cat {} + 2>/dev/null",
                ],
            )
            assert not any(secret.encode() in scan.output for secret in secret_values)
            # The grant travels with each command, never in the worker's own environment or files.
            assert token.encode() not in scan.output
            tokens.append(token)
            secret_values.append(token)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as probe:
                headers = {"Authorization": "Bearer " + token}
                forged = await probe.post(
                    "/api/agent-cli/operations",
                    headers=headers,
                    json={"operation": "tools.list", "requester_id": "@other:test"},
                )
                assert forged.status_code == 422
                missing = await probe.get(f"/api/agent-cli/calls/{uuid4()}", headers=headers)
                assert missing.status_code == 401
            results["steps"].append(
                "ordinary worker env/file credential scan; grant only in commands; forged selector and wrong call ID rejected",
            )
            return tuple(
                apply_exact_approval_decisions(
                    paused.requirements,
                    answered_calls((str(tool.tool_call_id) for tool in paused.tools), approved=True),
                ),
            )

        runtime = replace(
            runtime,
            runtime_paths=paths,
            config=config,
            orchestrator=SimpleNamespace(config=config, agent_cli_registry=registry, budgets=None),
            cli_approval_handler=approve,
        )
        from mindroom.api.main import app, initialize_api_app  # noqa: PLC0415 - resolve runtime before app setup

        initialize_api_app(app, paths)
        bind_agent_cli_registry(app, registry)
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
        serve = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started:
            if serve.done():
                await serve
            await asyncio.sleep(0.01)
        provider = ScriptedProvider()
        provider.install(patch)
        original_response = ai.ai_response

        async def response_with_capture(ctx, runtime_paths, config, *, sinks=None):
            # The turn's recorder holds the tool calls it completed, which the trace keeps.
            sinks = sinks or TurnSinks()
            recorder = sinks.turn_recorder or TurnRecorder(user_message=ctx.prompt)
            result = await original_response(ctx, runtime_paths, config, sinks=replace(sinks, turn_recorder=recorder))
            audit.capture_response(
                ctx.agent_mode,
                result.text,
                [asdict(entry) for entry in recorder.completed_tools],
                entity_name=ctx.entity_label,
                child=ctx.session_id.startswith("delegate:"),
            )
            return result

        patch.setattr(ai, "ai_response", response_with_capture)
        identity = runtime.execution_identity
        storage = create_session_storage("helper", config, paths, identity)

        state_root = resolve_agent_storage("helper", config, paths, identity).state_root
        command_args = {
            "config": config,
            "runtime_paths": paths,
            "target": runtime.target,
            "requester_id": runtime.requester_id,
            "membership_index": runtime.agent_reply_memberships,
        }

        async def respond(prompt):
            mode = resolve_agent_mode(paths, state_root, "helper", runtime.session_id)
            with tool_runtime_context(runtime):
                result = await ai.ai_response(
                    replace(
                        _turn_context(),
                        session_id=runtime.session_id,
                        agent_mode=mode,
                        run_id=None,
                        prompt=prompt,
                        execution_identity=identity,
                        supports_native_tool_approval=True,
                        show_tool_calls=True,
                    ),
                    paths,
                    config,
                )
            return result.text

        provider.steps = ["standard history sentinel"]
        initial = await respond("Remember this same-conversation history sentinel")
        assert "standard history sentinel" in str(initial), initial
        results["steps"].append("standard response persisted")
        assert "uses `minimal`" in mode_commands.handle_mode_command("helper minimal", **command_args)
        command = "\n".join(
            [
                "set -e",
                "mindroom-agent tools list",
                "mindroom-agent tools describe parity integration",
                'test -n "$MINDROOM_AGENT_CLI_TOKEN"',
                f'test "$MINDROOM_AGENT_CLI_URL" = "{primary_url}"',
                'test -z "${OPENAI_API_KEY:-}${MINDROOM_API_KEY:-}${MINDROOM_SANDBOX_PROXY_TOKEN:-}"',
                _call("parity", "integration", {"digest": hashlib.sha256(provider_key.encode()).hexdigest()}),
                _call("parity", "approved", {"value": "exact value"}),
                _call("delegate", "run_subagent", {"agent_name": "code", "task": "Return child done"}),
                _call("parity", "media", {}),
                "printf '%s\\n' 'same-agent persistent note' > smoke-note.md",
                "cat smoke-note.md",
            ],
        )
        provider.steps = [[("bash", {"command": command})], "child done", "minimal done"]
        result = await respond("Discover, integrate, approve, delegate, attach, and write note")
        assert "minimal done" in str(result), result
        assert len(approvals) == 1
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as probe:
            expired = await probe.post(
                "/api/agent-cli/operations",
                headers={"Authorization": "Bearer " + tokens[0]},
                json={"operation": "tools.list"},
            )
            assert expired.status_code == 401
        results["steps"].append("retired response grant rejected by actual API")
        assert len(provider.requests) == 4, len(provider.requests)
        minimal_requests = [provider.requests[1], provider.requests[3]]
        assert all(offered_tools(request) == ["bash"] for request in minimal_requests)
        projection = str(provider.requests[3].messages)
        for expected in (
            "primary credential accepted",
            "approved:exact value",
            "child done",
            "same-agent persistent note",
        ):
            assert expected in projection, expected
        # The provider layer, not the loop, serializes images, so the loop's request carries them as `Message.images`.
        assert any(message.images and message.files for message in provider.requests[3].messages)
        results["steps"].extend(
            [
                "minimal Bash-only requests",
                "CLI discovery",
                "main-only credential integration",
                "exact approval",
                "native delegated child",
                "image/file result",
                "workspace note",
            ],
        )
        assert "uses `standard`" in mode_commands.handle_mode_command("helper standard", **command_args)
        provider.steps = [[("read_file", {"file_name": "smoke-note.md"})], "standard done"]
        result = await respond("Read the same note and keep earlier history")
        assert "standard done" in str(result)
        final_request = provider.requests[-1]
        assert "same-agent persistent note" in str(final_request.messages)
        assert "standard history sentinel" in str(final_request.messages)
        assert "read_file" in offered_tools(final_request)
        assert len(storage.load_session(runtime.session_id).runs) == 3
        results["steps"].append("standard mode reads identical workspace note and prior history")
        # The standard parent runs a minimal copy of itself, which uses the real CLI in the same ordinary worker.
        provider.steps = [
            [("run_subagent", {"agent_name": "helper", "task": "List your tools", "minimal": True})],
            [("bash", {"command": "mindroom-agent tools list"})],
            "minimal child done",
            "parent after minimal child",
        ]
        result = await respond("Delegate a minimal copy of yourself")
        assert "parent after minimal child" in str(result), result
        parent_request, child_first, child_second, parent_final = provider.requests[-4:]
        run_subagent = next(tool for tool in parent_request.tools if tool.name == "run_subagent")
        assert "Subagents that support minimal mode: helper." in str(run_subagent.description)
        assert "minimal" in run_subagent.parameters["properties"]
        assert all(offered_tools(request) == ["bash"] for request in (child_first, child_second))
        listing = next(message.get_content_string() for message in child_second.messages if message.role == "tool")
        assert "integration" in listing, listing
        assert "approved" not in listing, listing
        assert "minimal child done" in str(parent_final.messages)
        results["steps"].append(
            "minimal subagent: Bash-only child lists tools through the agent's worker without gated ones",
        )
        audit.capture("provider", "all-model-requests", json.dumps(provider.requests, indent=2, default=str))
        audit.capture(
            "history",
            runtime.session_id,
            json.dumps([run.to_dict() for run in storage.load_session(runtime.session_id).runs], default=str),
        )
        results["requests"] = len(provider.requests)
    except BaseException as exc:
        failures.append(exc)
    finally:
        for operation in (
            shutdown_primary_worker_manager,
            worker_launch_binding.close,
            patch.undo,
            clear_api_server_address,
        ):
            try:
                operation()
            except Exception as exc:
                failures.append(exc)
        if server is not None:
            server.should_exit = True
        if serve is not None:
            try:
                await serve
            except BaseException as exc:
                failures.append(exc)
        try:
            sock.close()
        except Exception as exc:
            failures.append(exc)
        results["cleanup"] = cleanup_containers(client, prefix, audit)
        try:
            # uvicorn's `dictConfig` took the root handlers off the list `logging.shutdown` closes; closing the
            # log file handler writes its queued records before the file is read.
            for handler in logging.getLogger().handlers:
                handler.close()
            logging.shutdown()
        except Exception as exc:
            failures.append(exc)
        finally:
            stream_capture.close()
        try:
            audit.capture("primary-console", "primary-process-stdout-stderr", runtime_output.getvalue())
            if runtime_logs is not None:
                audit.capture_primary(runtime_logs)
            audit.verify()
            assert results["cleanup"], "Owned containers remain after cleanup"
        except Exception as exc:
            failures.append(exc)
        results["captures"] = audit.manifest()
        results["expected_worker_ids"] = sorted(audit.expected_workers)
        results["response_modes"] = audit.responses
        results["child_responses"] = audit.child_responses
        results["failures"] = [type(exc).__name__ for exc in failures]
        if not failures:
            results["status"] = "passed"
            results["steps"].append(
                "all worker/runtime logs, presentations, traces, model requests and history secret-checked",
            )
        (data / "result.json").write_text(json.dumps(results, indent=2))
        print(json.dumps(results, indent=2))
    if len(failures) == 1:
        raise failures[0]
    if failures:
        message = "Smoke workflow and cleanup failures"
        raise BaseExceptionGroup(message, failures)


def main() -> None:
    """Parse the worker image and persistent evidence directory for the manual run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(smoke(args.image, args.evidence_dir))


if __name__ == "__main__":
    main()

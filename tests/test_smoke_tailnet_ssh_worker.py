"""Tests for the tailnet SSH worker smoke and its gateway stand-in."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import socket
import subprocess
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from cluster.k8s.kind import smoke_tailnet_ssh_worker as smoke
from cluster.k8s.kind import tailnet_ssh_gateway_stand_in as stand_in

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import BinaryIO, Literal

_KUBECTL = ["kubectl", "--context", "kind-test"]
_PRIMARY = {
    "name": "mindroom",
    "image": "mindroom:test",
    "command": ["tini", "--", "/app/.venv/bin/mindroom", "run"],
    "imagePullPolicy": "IfNotPresent",
    "args": ["--api-port", "8765"],
    "ports": [{"name": "api", "containerPort": 8765}, {"name": "tailnet-ssh", "containerPort": 8769}],
    "env": [{"name": "MINDROOM_WORKER_BACKEND", "value": "kubernetes"}],
    "envFrom": [{"secretRef": {"name": "api-key"}}],
    "startupProbe": {"httpGet": {"path": "/api/health", "port": "api"}},
    "readinessProbe": {"httpGet": {"path": "/api/ready", "port": "api"}},
    "livenessProbe": {"httpGet": {"path": "/api/health", "port": "api"}},
    "securityContext": {"runAsNonRoot": True},
    "volumeMounts": [{"name": "storage", "mountPath": "/app/agent_data"}],
}
_DEPLOYMENT = {
    "kind": "Deployment",
    "metadata": {"name": smoke._RELEASE},
    "spec": {
        "replicas": 0,
        "template": {
            "metadata": {"labels": {"app.kubernetes.io/component": "runtime"}},
            "spec": {
                "serviceAccountName": "primary",
                "securityContext": {"fsGroup": 1000},
                "containers": [_PRIMARY],
                "volumes": [{"name": "storage", "persistentVolumeClaim": {"claimName": "storage"}}],
            },
        },
    },
}


_GATEWAY_CONTAINER = {
    "name": "tailnet-gateway",
    "image": "gateway:test",
    "env": [
        {"name": "TAILNET_SSH_PRIMARY_URL", "value": "http://primary.smoke.svc.cluster.local:8769"},
        {"name": "TAILNET_SSH_AUTH_KEY", "valueFrom": {"secretKeyRef": {"name": "render-only", "key": "auth-key"}}},
    ],
    "securityContext": {"readOnlyRootFilesystem": True},
    "volumeMounts": [{"name": "state", "mountPath": "/state"}],
}
_GATEWAY = {
    "kind": "Deployment",
    "metadata": {"name": f"{smoke._RELEASE}-tailnet-ssh"},
    "spec": {
        "template": {
            "metadata": {"labels": {"app.kubernetes.io/component": "tailnet-ssh"}},
            "spec": {
                "automountServiceAccountToken": False,
                "securityContext": {"fsGroup": 65532},
                "containers": [_GATEWAY_CONTAINER],
                "volumes": [{"name": "state", "persistentVolumeClaim": {"claimName": "gateway"}}],
            },
        },
    },
}


class _Tools:
    """Stands in for kubectl and helm: records every command, and answers those the smoke reads."""

    def __init__(
        self,
        *,
        provider_ids: tuple[str | None, ...] = ("kind://docker/test/node",),
        probe_phases: tuple[str | subprocess.TimeoutExpired | None, ...] = ("Succeeded",),
    ) -> None:
        self.commands: list[list[str]] = []
        self.probe_timeouts: list[float | None] = []
        self.namespace_exists = False
        self.applied: list[dict[str, Any]] = []
        self._provider_ids = provider_ids
        self._probe_phases = iter(probe_phases)

    def run(
        self,
        command: list[str],
        *,
        timeout: float | None = None,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if isinstance(body := kwargs.get("input"), str):
            self.applied.extend(json.loads(body)["items"])
        return subprocess.CompletedProcess(command, 0, stdout=self._answer(command, timeout=timeout), stderr="")

    def _answer(self, command: list[str], *, timeout: float | None) -> str:
        if command[5:8] == ["get", "pod", "tailnet-ssh-worker-probe"]:
            self.probe_timeouts.append(timeout)
            phase = next(self._probe_phases)
            if phase is None:
                raise subprocess.CalledProcessError(1, command, stderr="Error from server (NotFound): pod not found\n")
            if isinstance(phase, subprocess.TimeoutExpired):
                raise phase
            return f"{phase}\n"
        match command[3:5]:
            case ["get", "nodes"]:
                nodes = [
                    {"spec": {"providerID": provider_id} if provider_id else {}} for provider_id in self._provider_ids
                ]
                return json.dumps({"items": nodes})
            case ["create", "namespace"] if self.namespace_exists:
                raise subprocess.CalledProcessError(1, command, stderr="AlreadyExists")
        return ""

    def namespaces(self, verb: str) -> list[str]:
        """Return the namespaces the smoke ran ``kubectl <verb> namespace`` on."""
        return [command[5] for command in self.commands if command[3:5] == [verb, "namespace"]]


def _run_smoke(monkeypatch: pytest.MonkeyPatch, tools: _Tools) -> int:
    monkeypatch.setenv("TAILNET_SSH_SMOKE_CONTEXT", "kind-test")
    monkeypatch.setattr(smoke, "_render", lambda _namespace, _image: [_DEPLOYMENT, _GATEWAY])
    monkeypatch.setattr(smoke.subprocess, "run", tools.run)
    return smoke.main()


class _Clock:
    """Replace only the module's clock so polling and retries need no real sleeps."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


_NOT_KIND = [("aws:///eu-west-1a/i-0abc",), (None,), (), ("kind://docker/test/node", None)]


@pytest.mark.parametrize("provider_ids", _NOT_KIND)
def test_a_cluster_that_is_not_kind_is_left_untouched(
    monkeypatch: pytest.MonkeyPatch,
    provider_ids: tuple[str | None, ...],
) -> None:
    """Whatever the context points at, nothing is created or deleted unless every node is a kind node."""
    tools = _Tools(provider_ids=provider_ids)

    assert _run_smoke(monkeypatch, tools) == 1
    assert tools.commands == [[*_KUBECTL, "get", "nodes", "-o", "json"]]


@pytest.mark.parametrize("context", ["", "  "])
def test_a_context_that_names_nothing_is_refused(monkeypatch: pytest.MonkeyPatch, context: str) -> None:
    """An empty ``--context`` makes kubectl use the kubeconfig's current context, so no command is run with one."""
    tools = _Tools()
    monkeypatch.setattr(smoke.subprocess, "run", tools.run)
    monkeypatch.setenv("TAILNET_SSH_SMOKE_CONTEXT", context)

    assert smoke.main() == 1
    assert tools.commands == []


def test_a_namespace_the_run_could_not_create_is_not_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A namespace that already exists is someone else's: the run fails and neither writes to it nor deletes it."""
    tools = _Tools()
    tools.namespace_exists = True

    assert _run_smoke(monkeypatch, tools) == 1
    assert [command[3] for command in tools.commands] == ["get", "create"]


def test_the_run_deletes_only_the_namespace_it_created_in_the_context_it_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each run makes a namespace of its own, deletes that one alone, and never leaves the context to kubectl."""
    tools = _Tools()

    assert _run_smoke(monkeypatch, tools) == 0
    [created] = tools.namespaces("create")
    assert re.fullmatch(r"tailnet-ssh-smoke-[0-9a-f]{8}", created)
    assert tools.namespaces("delete") == [created]
    kubectl = [command for command in tools.commands if command[0] == "kubectl"]
    assert all(command[:3] == _KUBECTL for command in kubectl)
    assert all(created in command for command in kubectl if command[3] != "get" or command[4] != "nodes")


def test_the_charts_gateway_is_never_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    """Apply the chart once: keep the primary's owner Deployment, never apply the real gateway Deployment."""
    tools = _Tools()

    assert _run_smoke(monkeypatch, tools) == 0
    assert [doc for doc in tools.applied if doc["kind"] == "Deployment"] == [_DEPLOYMENT]
    assert {doc["metadata"]["name"] for doc in tools.applied if doc["kind"] == "Pod"} == {
        "tailnet-ssh-worker-probe",
        "tailnet-ssh-gateway-stand-in",
    }


@pytest.mark.parametrize(
    ("phases", "timeout", "sleeps", "poll_timeouts", "error"),
    [
        pytest.param(
            ("Pending", "Pending", "Running", "Succeeded"),
            30,
            [2.0, 2.0, 2.0],
            [30.0, 28.0, 26.0, 24.0],
            None,
            id="succeeded",
        ),
        pytest.param(("Running", "Failed"), 30, [2.0], [30.0, 28.0], "entered phase Failed", id="failed"),
        pytest.param(("Running", "Running"), 1, [1.0], [1.0, 1.0], "after 1s (last phase: Running)", id="timeout"),
        pytest.param(("Running", "Succeeded"), 1, [1.0], [1.0, 1.0], None, id="succeeded-on-final-poll"),
        pytest.param(("Running",), 0, [], [1.0], "after 0s (last phase: Running)", id="zero-budget"),
        pytest.param((None,), 30, [], [30.0], "NotFound", id="missing"),
        pytest.param(
            (subprocess.TimeoutExpired("kubectl get pod", 30, stderr=b"apiserver slow\n"),),
            30,
            [],
            [30.0],
            "timed out after 30 seconds: apiserver slow",
            id="kubectl-timeout",
        ),
    ],
)
def test_smoke_polls_until_the_probe_finishes_or_times_out(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    phases: tuple[str | subprocess.TimeoutExpired | None, ...],
    timeout: int,
    sleeps: list[float],
    poll_timeouts: list[float],
    error: str | None,
) -> None:
    """Poll through pending phases and capture diagnostics before cleaning up a failed run."""
    tools = _Tools(probe_phases=phases)
    clock = _Clock()
    monkeypatch.setattr(smoke, "time", clock)
    monkeypatch.setenv("TAILNET_SSH_SMOKE_TIMEOUT_SECONDS", str(timeout))

    assert _run_smoke(monkeypatch, tools) == (0 if error is None else 1)
    assert clock.sleeps == sleeps
    [created] = tools.namespaces("create")
    ns = [*_KUBECTL, "-n", created]
    poll = [*ns, "get", "pod", "tailnet-ssh-worker-probe", "-o", "jsonpath={.status.phase}"]
    assert tools.commands.count(poll) == len(phases)
    if error is None:
        assert [*ns, "describe", "pods"] not in tools.commands
        prefix = "[smoke] pod/tailnet-ssh-worker-probe phase="
        stdout = capsys.readouterr().out
        assert [line for line in stdout.splitlines() if line.startswith(prefix)] == [
            f"{prefix}{phase}" for phase in dict.fromkeys(phases)
        ]
    else:
        stderr = capsys.readouterr().err
        assert stderr.startswith("[error] tailnet SSH smoke failed: ")
        assert error in stderr
        assert tools.commands[-4:] == [
            [*ns, "describe", "pods"],
            [*ns, "logs", "tailnet-ssh-worker-probe"],
            [*ns, "logs", "tailnet-ssh-gateway-stand-in"],
            [*_KUBECTL, "delete", "namespace", created, "--timeout=300s"],
        ]
    assert tools.probe_timeouts == poll_timeouts


def test_smoke_gives_kubectl_a_full_second_with_a_subsecond_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """A poll with 0.5 seconds remaining still gets a one-second subprocess timeout."""
    tools = _Tools(probe_phases=("Running", "Succeeded"))
    clock = _Clock()
    monkeypatch.setattr(smoke, "time", clock)
    monkeypatch.setattr(smoke, "_PROBE_POLL_INTERVAL_SECONDS", 0.5)
    monkeypatch.setenv("TAILNET_SSH_SMOKE_TIMEOUT_SECONDS", "1")

    assert _run_smoke(monkeypatch, tools) == 0
    assert clock.sleeps == [0.5]
    assert tools.probe_timeouts == [1.0, 1.0]


def test_the_probe_runs_in_the_charts_primary_pod_with_only_its_command_replaced() -> None:
    """The probe's access and environment are the chart's: its pod is the Deployment's, minus what serves the API."""
    manifests = smoke._manifest([_DEPLOYMENT, _GATEWAY])

    _deployment, pod, _gateway = manifests["items"]
    [probe] = pod["spec"]["containers"]
    assert pod["metadata"]["labels"] == {"app.kubernetes.io/component": "runtime"}
    assert pod["spec"]["serviceAccountName"] == "primary"
    assert pod["spec"]["securityContext"] == {"fsGroup": 1000}
    assert pod["spec"]["restartPolicy"] == "Never"
    assert probe == {
        "name": "mindroom",
        "image": "mindroom:test",
        "imagePullPolicy": "IfNotPresent",
        "command": ["python", "-c", smoke._PROBE.read_text(encoding="utf-8")],
        # The gateway's Service routes to the port named tailnet-ssh.
        "ports": _PRIMARY["ports"],
        "env": _PRIMARY["env"],
        "envFrom": _PRIMARY["envFrom"],
        "securityContext": _PRIMARY["securityContext"],
        "volumeMounts": _PRIMARY["volumeMounts"],
    }
    assert pod["spec"]["volumes"] == _DEPLOYMENT["spec"]["template"]["spec"]["volumes"]


def test_the_gateways_stand_in_is_the_charts_gateway_pod_running_the_primarys_image() -> None:
    """The stand-in has the gateway's labels, by which the chart's policies admit it, and its address of the primary."""
    manifests = smoke._manifest([_DEPLOYMENT, _GATEWAY])

    _deployment, _probe, pod = manifests["items"]
    assert pod["metadata"]["labels"] == {"app.kubernetes.io/component": "tailnet-ssh"}
    assert pod["spec"] == {
        "automountServiceAccountToken": False,
        "securityContext": {"fsGroup": 65532},
        "restartPolicy": "Never",
        "containers": [
            {
                "name": "tailnet-gateway",
                # The gateway's image is not in kind, and the primary's has Python.
                "image": "mindroom:test",
                "imagePullPolicy": "IfNotPresent",
                "command": ["python", "-c", smoke._GATEWAY_STAND_IN.read_text(encoding="utf-8")],
                "env": [_GATEWAY_CONTAINER["env"][0]],
                "securityContext": {"readOnlyRootFilesystem": True},
            },
        ],
        # Not the claim that holds the gateway's node keys.
        "volumes": [],
    }


def _serve_once(answer: bytes) -> tuple[int, Callable[[], bytes]]:
    """Serve one connection on a local port: send ``answer``, then read until the client closes.

    Returns the port, and a function that waits for that close and returns what the client sent.
    """
    received = bytearray()
    server = socket.create_server(("127.0.0.1", 0))

    def serve() -> None:
        with server, server.accept()[0] as connection:
            connection.sendall(answer)
            # A client that closes before it has read all of the answer resets the connection.
            with contextlib.suppress(ConnectionResetError):
                while data := connection.recv(1024):
                    received.extend(data)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    def sent() -> bytes:
        thread.join(timeout=10)
        return bytes(received)

    return server.getsockname()[1], sent


@contextlib.contextmanager
def _refusing_port() -> Iterator[int]:
    """Reserve a loopback port that refuses connections until the context exits.

    Binding without ``listen()`` keeps the port reserved against concurrent binds
    and ephemeral self-connects while the kernel rejects ``connect()`` with ``RST``.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        yield sock.getsockname()[1]


@pytest.mark.parametrize(
    "failure",
    [None, socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure"), ConnectionRefusedError()],
    ids=["immediate", "dns", "connection-refused"],
)
def test_the_stand_in_sends_the_workers_banner_even_after_a_transient_error(
    monkeypatch: pytest.MonkeyPatch,
    failure: OSError | None,
) -> None:
    """Relay the SSH banner to the primary, retrying a failed initial worker dial."""
    sshd_port, _ = _serve_once(b"SSH-2.0-OpenSSH_10.0\r\n")
    primary_port, told = _serve_once(f"127.0.0.1 {sshd_port}\n".encode())
    monkeypatch.setenv("TAILNET_SSH_PRIMARY_URL", f"http://127.0.0.1:{primary_port}")

    errors = iter((failure, None))
    original_makefile = socket.socket.makefile

    def dial(address: tuple[str, int], timeout: float) -> socket.socket:
        if address[1] == sshd_port and (error := next(errors)) is not None:
            raise error
        return socket.create_connection(address, timeout)

    def makefile(connection: socket.socket, mode: Literal["rb"]) -> BinaryIO:
        if connection.getpeername()[1] == sshd_port:
            assert connection.gettimeout() == stand_in._WORKER_ATTEMPT_TIMEOUT_SECONDS
        return original_makefile(connection, mode)

    monkeypatch.setattr(stand_in, "socket", SimpleNamespace(create_connection=dial))
    monkeypatch.setattr(stand_in, "time", _Clock())
    # The retry has only a fraction of a second left to connect, but gets the full read timeout.
    monkeypatch.setattr(stand_in, "_WORKER_TIMEOUT_SECONDS", 0.75)
    monkeypatch.setattr(socket.socket, "makefile", makefile)

    stand_in.main()

    assert told() == b"SSH-2.0-"


def test_the_stand_in_raises_when_it_cannot_reach_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker port that never answers fails the stand-in rather than returning a banner."""
    monkeypatch.setattr(stand_in, "_WORKER_TIMEOUT_SECONDS", 0.0)
    with _refusing_port() as worker_port:
        primary_port, told = _serve_once(f"127.0.0.1 {worker_port}\n".encode())
        monkeypatch.setenv("TAILNET_SSH_PRIMARY_URL", f"http://127.0.0.1:{primary_port}")

        with pytest.raises(ConnectionRefusedError):
            stand_in.main()

    assert told() == b""


def test_the_stand_in_reraises_dns_errors_at_the_worker_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clamp the retry to the remaining budget and preserve the DNS error instead of sending a banner."""
    primary_port, told = _serve_once(b"worker.smoke.svc.cluster.local 2222\n")
    clock = _Clock()
    timeouts: list[float] = []
    failure = socket.gaierror(socket.EAI_AGAIN, "temporary DNS failure")

    def dial(address: tuple[str, int], timeout: float) -> socket.socket:
        if address[0] == "127.0.0.1":
            return socket.create_connection(address, timeout)
        timeouts.append(timeout)
        if len(timeouts) == 2:
            clock.now += timeout
        raise failure

    monkeypatch.setenv("TAILNET_SSH_PRIMARY_URL", f"http://127.0.0.1:{primary_port}")
    monkeypatch.setattr(stand_in, "socket", SimpleNamespace(create_connection=dial))
    monkeypatch.setattr(stand_in, "time", clock)
    monkeypatch.setattr(stand_in, "_WORKER_TIMEOUT_SECONDS", 0.75)

    with pytest.raises(socket.gaierror) as exc:
        stand_in.main()

    assert exc.value is failure
    assert told() == b""
    assert timeouts == [0.75, 0.25]


def test_the_runtime_chart_renders_a_kubernetes_primary_from_the_smokes_values() -> None:
    """Render the chart and build the exact manifest the smoke would apply."""
    if shutil.which("helm") is None:
        pytest.skip("helm is required for rendered chart checks")
    image = "ghcr.io/mindroom-ai/mindroom:latest"
    docs = smoke._render("smoke", image)
    [gateway] = [
        doc for doc in docs if doc["kind"] == "Deployment" and doc["metadata"]["name"].endswith("-tailnet-ssh")
    ]
    key, value = "app.kubernetes.io/component", "tailnet-ssh"
    items = smoke._manifest(docs)["items"]
    assert {"Role", "RoleBinding", "ServiceAccount", "PersistentVolumeClaim"} <= {doc["kind"] for doc in items}
    assert gateway not in items
    assert gateway["kind"] == "Deployment"
    assert gateway["spec"]["template"]["metadata"]["labels"][key] == value
    names = {(doc["kind"], doc["metadata"]["name"]) for doc in docs}
    # The policy that admits the gateway to a marked worker's sshd, and the gateway's own, which lets it dial there.
    assert ("NetworkPolicy", f"{smoke._RELEASE}-tailnet-ssh-workers") in names
    assert ("NetworkPolicy", f"{smoke._RELEASE}-tailnet-ssh") in names
    [deployment] = [doc for doc in docs if doc["kind"] == "Deployment" and doc is not gateway]
    assert deployment["metadata"]["name"] == smoke._RELEASE
    assert deployment["spec"]["replicas"] == 0
    [primary] = deployment["spec"]["template"]["spec"]["containers"]
    assert "tailnet-ssh" in {port["name"] for port in primary["ports"]}
    env = {entry["name"]: entry.get("value") for entry in primary["env"]}
    assert env["MINDROOM_TAILNET_SSH_PORT"] == "8769"
    assert env["MINDROOM_WORKER_BACKEND"] == "kubernetes"
    assert env["MINDROOM_KUBERNETES_WORKER_NAMESPACE"] == "smoke"
    assert env["MINDROOM_KUBERNETES_WORKER_IMAGE"] == "ghcr.io/mindroom-ai/mindroom:latest"


@pytest.mark.parametrize("image", ["mindroom", "localhost:5000/mindroom", ":latest"])
def test_an_image_without_a_tag_is_refused(image: str) -> None:
    """The chart takes the repository and the tag apart, so the smoke needs both."""
    with pytest.raises(ValueError, match="repository:tag"):
        smoke._chart_values(image)

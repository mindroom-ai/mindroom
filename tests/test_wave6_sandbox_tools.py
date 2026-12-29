"""Tests for native Wave 6 Batch 4 container & sandbox toolkits (docker, daytona, plus Batch 4 grants/migration)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from mindroom.config.main import Config, ConfigRuntimeValidationError
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import resolve_runtime_paths
from mindroom.tool_approval_grants import grant_operation
from mindroom.tool_system.registry import builtin_tool_registry

if TYPE_CHECKING:
    from pathlib import Path


class _FakeDockerContainer:
    def __init__(self, cid: str, name: str, image: object = None) -> None:
        self.id = cid
        self.name = name
        self.image = image
        self.status = "running"
        self.attrs = {"Id": cid, "Created": "2026-01-01T00:00:00Z"}
        self.ports = {"80/tcp": [{"HostPort": "8080"}]}
        self.labels = {"env": "test"}
        self.events: list[str] = []

    def logs(self, *, tail: int, stream: bool) -> bytes:
        assert not stream
        return f"last-{tail}-lines".encode()

    def start(self) -> None:
        self.events.append("start")

    def stop(self, *, timeout: int) -> None:
        self.events.append(f"stop:{timeout}")

    def remove(self, *, force: bool, v: bool) -> None:
        self.events.append(f"remove:{force}:{v}")

    def exec_run(self, command: str) -> tuple[int, bytes]:
        return (0, f"ran:{command}".encode())


def test_docker_inspect_container_resource_and_include_tools() -> None:
    """DockerTools separates inspect/container/resource cleanly, handles dangling images and detach=False, and filters include_tools."""
    docker_cls = cast("Any", builtin_tool_registry().factory("docker")())

    # include_tools filtering validates names and exposes only requested tools.
    inspect_only = docker_cls(include_tools=["docker_inspect"])
    assert set(inspect_only.functions) == {"docker_inspect"}
    container_only = docker_cls(include_tools=["docker_container"])
    assert set(container_only.functions) == {"docker_container"}
    for invalid in ("stop_container", "list_containers", "not_a_real_docker_tool"):
        with pytest.raises(ValueError, match="not present in the toolkit"):
            docker_cls(include_tools=[invalid])

    c1 = _FakeDockerContainer("cid-1", "web", image=None)  # dangling/deleted image
    net_events: list[str] = []
    fake_net = SimpleNamespace(
        id="net-1",
        name="app-net",
        attrs={"Driver": "bridge", "Scope": "local", "Containers": {"cid-1": {}}},
        connect=lambda cid: net_events.append(f"connect:{cid}"),
        disconnect=lambda cid: net_events.append(f"disconnect:{cid}"),
        remove=lambda: net_events.append("remove"),
    )
    fake_client = SimpleNamespace(
        containers=SimpleNamespace(
            list=lambda **_kw: [c1],
            get=lambda _cid: c1,
            run=lambda **kw: b"inline-output" if not kw["detach"] else c1,
        ),
        images=SimpleNamespace(
            list=lambda: [SimpleNamespace(id="img-1", tags=["alpine:latest"], attrs={"Size": 5}, labels={})],
            get=lambda _i: SimpleNamespace(attrs={"Id": "img-1"}, tag=lambda repo, tag=None: None),  # noqa: ARG005
            build=lambda **_kw: (SimpleNamespace(id="built-1"), []),
            remove=lambda _i, *, force=False: None,  # noqa: ARG005
        ),
        volumes=SimpleNamespace(
            list=lambda: [SimpleNamespace(name="v1", attrs={"Driver": "local"})],
            create=lambda **_kw: SimpleNamespace(name="v1"),
            get=lambda _v: SimpleNamespace(attrs={"Name": "v1"}, remove=lambda *, force=False: None),  # noqa: ARG005
        ),
        networks=SimpleNamespace(
            list=lambda: [fake_net],
            create=lambda **_kw: fake_net,
            get=lambda _n: fake_net,
        ),
        api=SimpleNamespace(pull=lambda *_a, **_kw: [{"status": "done"}]),
    )

    tool = docker_cls()
    tool._client = fake_client

    listed = json.loads(tool.docker_inspect("list_containers"))
    assert listed[0]["image"] is None
    assert tool.docker_inspect("get_container_logs", target="web", tail=25) == "last-25-lines"
    assert json.loads(tool.docker_inspect("list_images"))[0]["id"] == "img-1"

    assert tool.docker_container("run", image="alpine", detach=False) == "inline-output"
    assert "cid-1" in tool.docker_container("run", image="alpine", ports={"80/tcp": 8080})
    assert tool.docker_container("exec", container_id="web", command="whoami") == "ran:whoami"
    assert "stopped" in tool.docker_container("stop", container_id="web", timeout=5)
    assert "removed" in tool.docker_container("remove", container_id="web", force=True, remove_volumes=True)
    assert c1.events == ["stop:5", "remove:True:True"]

    assert "pulled successfully" in tool.docker_resource("pull_image", name="alpine", tag="3.20")
    assert "built-1" in tool.docker_resource("build_image", path=".", tag="app:dev")
    assert "connected" in tool.docker_resource("connect_network", name="app-net", container_id="cid-1")
    assert "disconnected" in tool.docker_resource("disconnect_network", name="app-net", container_id="cid-1")
    assert net_events == ["connect:cid-1", "disconnect:cid-1"]


def test_wave6_batch4_action_scoped_grants_and_fail_closed_migration(tmp_path: Path) -> None:
    """Batch 4 tools bind timed grants per action and fail closed on retired approval rules."""
    registry = builtin_tool_registry()
    config = Config.model_validate(
        {
            "models": {"default": {"provider": "openai", "id": "test-model"}},
            "agents": {"ops": {"display_name": "Ops", "tools": ["docker", "e2b", "daytona"]}},
        },
    )

    for toolkit, fn, a1, a2 in (
        ("docker", "docker_inspect", "list_containers", "get_container_logs"),
        ("docker", "docker_container", "stop", "remove"),
        ("docker", "docker_resource", "pull_image", "remove_image"),
        ("e2b", "e2b_run", "python", "command"),
        ("e2b", "e2b_files", "upload", "download"),
        ("e2b", "e2b_lifecycle", "set_timeout", "shutdown"),
        ("daytona", "daytona_run", "code", "shell"),
        ("daytona", "daytona_files", "create_file", "delete_file"),
    ):
        op1 = grant_operation(config, fn, {"action": a1}, tools=registry, toolkit_name=toolkit)
        op2 = grant_operation(config, fn, {"action": a2}, tools=registry, toolkit_name=toolkit)
        assert op1 is not None
        assert op2 is not None
        assert op1 != op2

    runtime_paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    for toolkit, retired in (
        ("docker", "exec_in_container"),
        ("docker", "list_containers"),
        ("e2b", "run_python_code"),
        ("e2b", "upload_file"),
        ("daytona", "run_code"),
        ("daytona", "delete_file"),
        ("daytona", "change_directory"),
    ):
        with pytest.raises(ConfigRuntimeValidationError, match=retired):
            validate_config_with_runtime(
                {
                    "models": {"default": {"provider": "openai", "id": "test-model"}},
                    "agents": {"ops": {"display_name": "Ops", "tools": [toolkit]}},
                    "tool_approval": {
                        "default": "auto_approve",
                        "rules": [{"match": retired, "action": "require_approval"}],
                    },
                },
                runtime_paths,
            )


def test_docker_client_isolates_ambient_docker_config_for_pull_and_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Docker client pinning prevents docker-py pull/build from reloading ambient DOCKER_CONFIG credentials."""
    import docker.auth  # noqa: PLC0415
    from docker.api.build import BuildApiMixin  # noqa: PLC0415

    import mindroom.tools.docker as docker_module  # noqa: PLC0415

    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "auths": {"https://index.docker.io/v1/": {"auth": "dXNlcjpzZWNyZXQ="}},
                "proxies": {"default": {"httpProxy": "http://ambient-proxy:8080"}},
            },
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path))

    fake_api = SimpleNamespace(credstore_env=None, _auth_configs=None, _proxy_configs=None, _general_configs=None)
    fake_client = SimpleNamespace(api=fake_api)
    docker_module._isolate_docker_client(fake_client)

    assert docker.auth.get_config_header(fake_api, "docker.io") is None
    headers: dict[str, str] = {}
    BuildApiMixin._set_auth_headers(fake_api, headers)
    assert headers == {}
    assert fake_api._proxy_configs.get_environment() == {}

    build_kwargs: list[dict[str, object]] = []
    docker_cls = cast("Any", builtin_tool_registry().factory("docker")())
    tool = docker_cls()
    tool._client = SimpleNamespace(
        images=SimpleNamespace(
            build=lambda **kw: (build_kwargs.append(dict(kw)) or SimpleNamespace(id="b1"), []),
        ),
    )
    assert "b1" in tool.docker_resource("build_image", path=".", tag="app:test")
    assert build_kwargs[0]["use_config_proxy"] is False

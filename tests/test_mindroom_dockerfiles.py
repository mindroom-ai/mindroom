"""Checks for MindRoom container process reaping defaults."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import uvicorn

from mindroom.api import sandbox_runner_app

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MINDROOM_DOCKERFILES = (
    _REPO_ROOT / "local/instances/deploy/Dockerfile.mindroom",
    _REPO_ROOT / "local/instances/deploy/Dockerfile.mindroom-minimal",
)
_RUNTIME_DEPLOYMENT_TEMPLATE = _REPO_ROOT / "cluster/k8s/runtime/templates/deployment.yaml"
_INSTANCE_DEPLOYMENT_TEMPLATE = _REPO_ROOT / "cluster/k8s/instance/templates/deployment-mindroom.yaml"
_INSTANCE_HELPERS_TEMPLATE = _REPO_ROOT / "cluster/k8s/instance/templates/_helpers.tpl"
_PLATFORM_BACKEND_DOCKERFILE = _REPO_ROOT / "saas-platform/Dockerfile.platform-backend"
_PLATFORM_FRONTEND_DOCKERFILE = _REPO_ROOT / "saas-platform/Dockerfile.platform-frontend"
_SANDBOX_RUNNER_SCRIPT = _REPO_ROOT / "run-sandbox-runner.sh"


def _apt_install_packages(dockerfile_text: str) -> set[str]:
    match = re.search(r"apt-get install -y (?P<packages>.*?)\\\s*&&", dockerfile_text, re.DOTALL)
    assert match is not None
    return {package for package in match.group("packages").split() if not package.startswith("-") and package != "\\"}


def _assert_command_starts_with_tini(template_text: str, command: str) -> None:
    escaped_command = re.escape(command)
    block_list_pattern = rf"command:\s*\n\s*-\s*tini\s*\n\s*-\s*--\s*\n\s*-\s*{escaped_command}(?=\s)"
    inline_list_pattern = rf"command:\s*\[\s*\"tini\"\s*,\s*\"--\"\s*,\s*\"{escaped_command}\""

    assert re.search(block_list_pattern, template_text) or re.search(inline_list_pattern, template_text)


def test_apt_install_packages_ignores_flags_and_line_continuations() -> None:
    """Dockerfile package parsing should tolerate multiline apt install formatting."""
    text = """RUN apt-get update && apt-get install -y --no-install-recommends \\
    bash \\
    git \\
    && apt-get clean
"""

    assert _apt_install_packages(text) == {"bash", "git"}


def test_mindroom_runtime_images_run_under_tini() -> None:
    """MindRoom containers need an init process to reap orphaned subprocesses."""
    for dockerfile in _MINDROOM_DOCKERFILES:
        text = dockerfile.read_text(encoding="utf-8").split(" AS final", maxsplit=1)[1]

        assert "tini" in _apt_install_packages(text)
        assert 'ENTRYPOINT ["tini", "--"]' in text
        assert 'CMD ["/app/.venv/bin/mindroom", "run"]' in text


def test_mindroom_runtime_images_opt_into_dashboard_asset_build() -> None:
    """The runtime image should ship dashboard assets without runtime Bun."""
    project_installs = ("uv pip install", "uv sync --locked --no-dev")
    for dockerfile, install in zip(_MINDROOM_DOCKERFILES, project_installs, strict=True):
        text = dockerfile.read_text(encoding="utf-8")
        frontend_copy_index = text.index("COPY frontend /app/frontend")
        final_stage_index = text.index(" AS final")
        builder_after_frontend = text[frontend_copy_index:final_stage_index]
        frontend_build_env_index = builder_after_frontend.index("ENV MINDROOM_BUILD_FRONTEND=1")
        project_install_index = builder_after_frontend.index(install)

        assert frontend_build_env_index < project_install_index
        assert "MINDROOM_BUILD_FRONTEND=1" in builder_after_frontend
        assert "PUPPETEER_SKIP_DOWNLOAD=true" in builder_after_frontend
        assert "--reinstall-package mindroom" in builder_after_frontend
        assert "rm -rf frontend/node_modules" in builder_after_frontend
        assert "bun install --frozen-lockfile" not in text


def test_full_image_exports_locked_dependencies_separately_from_runtime_source() -> None:
    """A source-only change should not invalidate the full image's large dependency layer."""
    text = _MINDROOM_DOCKERFILES[0].read_text(encoding="utf-8")
    dependencies, final = text.split(" AS final", maxsplit=1)
    assert (
        "uv sync --locked --no-install-project --no-dev --all-extras --no-extra sentence_transformers" in dependencies
    )
    assert "COPY --link --from=dependencies --chown=1000:1000 /app/.venv /app/.venv" in final
    assert "--python /app/.venv/bin/python --prefix /project-install --no-deps --editable ." in dependencies
    assert "type=bind,from=dependencies,source=/app/.venv,target=/app/.venv" in dependencies
    assert "COPY --from=builder --chown=1000:1000 /project-install /app/.venv" in final


def test_runtime_docker_context_excludes_wheel_build_outputs() -> None:
    """Wheels and local dashboards must not seed the image build with stale Bun packages or generated assets."""
    ignore = (_REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert {"frontend/node_modules", "frontend/dist", "frontend/.vite", ".frontend-build", "dist"} <= set(ignore)


def test_full_mindroom_runtime_image_bundles_browser_runtime_packages() -> None:
    """The full runtime image should support browser and media-capable worker tools."""
    text = (_REPO_ROOT / "local/instances/deploy/Dockerfile.mindroom").read_text(encoding="utf-8")
    packages = _apt_install_packages(text.split(" AS final", maxsplit=1)[1])

    assert {
        "chromium",
        "ffmpeg",
        "fonts-dejavu-core",
        "fonts-liberation",
        "fonts-noto-cjk",
        "fonts-noto-color-emoji",
        "nodejs",
    } <= packages


def test_full_mindroom_runtime_image_bundles_tailnet_ssh_packages() -> None:
    """A worker serves tailnet SSH with the image's sshd and SFTP server, and file sync with its rsync."""
    text = (_REPO_ROOT / "local/instances/deploy/Dockerfile.mindroom").read_text(encoding="utf-8")
    packages = _apt_install_packages(text.split(" AS final", maxsplit=1)[1])

    assert {"openssh-server", "rsync"} <= packages
    install = next(
        line
        for line in text.replace("\\\n", " ").splitlines()
        if line.startswith("RUN apt-get ") and "openssh-server" in line
    )
    assert re.search(r"openssh-server .*&& rm -f /etc/ssh/ssh_host_\*", install)


def test_mindroom_runtime_images_keep_git_ssh_support_when_disabling_recommends() -> None:
    """Git-over-SSH needs an explicit SSH client when apt recommendations are disabled."""
    for dockerfile in _MINDROOM_DOCKERFILES:
        text = dockerfile.read_text(encoding="utf-8").split(" AS final", maxsplit=1)[1]
        install_args_match = re.search(r"apt-get install -y (?P<args>.*?)\\\s*&&", text, re.DOTALL)
        assert install_args_match is not None
        install_args = install_args_match.group("args").split()

        if "--no-install-recommends" in install_args:
            assert "openssh-client" in _apt_install_packages(text)


def test_kubernetes_command_overrides_run_under_tini() -> None:
    """Kubernetes command overrides bypass image entrypoints, so add tini explicitly."""
    runtime_template = _RUNTIME_DEPLOYMENT_TEMPLATE.read_text(encoding="utf-8")
    instance_helpers = _INSTANCE_HELPERS_TEMPLATE.read_text(encoding="utf-8")

    _assert_command_starts_with_tini(runtime_template, "/app/.venv/bin/mindroom")
    _assert_command_starts_with_tini(runtime_template, "/app/run-sandbox-runner.sh")
    _assert_command_starts_with_tini(instance_helpers, "/app/run-sandbox-runner.sh")


def test_socket_holder_images_ship_the_standalone_entrypoint() -> None:
    """The chart selects a script shipped by both runtime images and runs the daemon under tini."""
    script = "/app/src/mindroom/api/socket_holder_cli.py"
    assert (_REPO_ROOT / script.removeprefix("/app/")).is_file()
    for dockerfile in _MINDROOM_DOCKERFILES:
        text = dockerfile.read_text(encoding="utf-8")
        assert "COPY src /app/src" in text
        assert "compileall -q /app/src" in text

    for template in (_RUNTIME_DEPLOYMENT_TEMPLATE, _INSTANCE_DEPLOYMENT_TEMPLATE):
        holder = template.read_text(encoding="utf-8").split("- name: api-socket-holder", maxsplit=1)[1]
        _assert_command_starts_with_tini(holder.split("startupProbe:", maxsplit=1)[0], "/bin/sh")
        assert f"python -I -S {script}" in holder


def test_sandbox_runner_script_imports_existing_public_runtime_serializer() -> None:
    """The sandbox sidecar startup script should import the actual constants helper."""
    text = _SANDBOX_RUNNER_SCRIPT.read_text(encoding="utf-8")

    assert "from mindroom.constants import resolve_primary_runtime_paths, write_startup_manifest" in text


def test_sandbox_runner_script_writes_startup_manifest_expected_by_app() -> None:
    """The sandbox sidecar app boots from a startup manifest path, not raw runtime JSON."""
    text = _SANDBOX_RUNNER_SCRIPT.read_text(encoding="utf-8")

    assert "MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH" in text
    assert 'startup_manifest_path="$(' in text
    assert 'export MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH="${startup_manifest_path}"' in text
    assert 'export MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH="$(' not in text
    assert "MINDROOM_RUNTIME_PATHS_JSON" not in text


def test_sandbox_runner_script_serves_through_the_runner_entrypoint() -> None:
    """The sidecar starts uvicorn through the runner's entrypoint, and no workspace module can shadow MindRoom's."""
    text = _SANDBOX_RUNNER_SCRIPT.read_text(encoding="utf-8")

    assert "exec /app/.venv/bin/python -P -s -m mindroom.api.sandbox_runner_app\n" in text
    assert "/app/.venv/bin/python -P -s - <<'PY'\n" in text
    assert "-m uvicorn" not in text


def test_sandbox_runner_logs_uvicorn_info_to_stdout_and_warnings_to_stderr() -> None:
    """Log collectors read stderr as errors, so only uvicorn's warnings and errors go there; request lines omit queries."""
    probe = """
import logging.config

from unittest.mock import patch

from mindroom.api import sandbox_runner_app


def run(_app, *, log_config, **_kwargs):
    logging.config.dictConfig(log_config)
    logging.getLogger("uvicorn.error").info("Uvicorn running on http://0.0.0.0:8766")
    logging.getLogger("uvicorn.error").warning("Invalid HTTP request received.")
    logging.getLogger("uvicorn.error").error("Exception in ASGI application")
    logging.getLogger("uvicorn.access").info('%s - "%s %s HTTP/%s" %d', "10.0.0.1:5000", "GET", "/healthz?token=http-token", "1.1", 200)
    logging.getLogger("uvicorn.error").info('%s - "WebSocket %s" [accepted]', "10.0.0.1:5001", "/stream?token=ws-token")


with patch.object(sandbox_runner_app.uvicorn, "run", run):
    sandbox_runner_app._main()
"""
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True, timeout=120)

    assert result.stdout.splitlines() == [
        "INFO:     Uvicorn running on http://0.0.0.0:8766",
        'INFO:     10.0.0.1:5000 - "GET /healthz HTTP/1.1" 200 OK',
        'INFO:     10.0.0.1:5001 - "WebSocket /stream" [accepted]',
    ]
    assert result.stderr.splitlines() == [
        "WARNING:  Invalid HTTP request received.",
        "ERROR:    Exception in ASGI application",
    ]


@pytest.mark.parametrize(("port_env", "port"), [(None, 8766), ("", 8766), ("9123", 9123)])
def test_sandbox_runner_serves_every_interface_on_the_configured_port(
    monkeypatch: pytest.MonkeyPatch,
    port_env: str | None,
    port: int,
) -> None:
    """The runner listens on every interface, at its configured port or 8766 when that is unset or empty."""
    if port_env is None:
        monkeypatch.delenv("MINDROOM_SANDBOX_RUNNER_PORT", raising=False)
    else:
        monkeypatch.setenv("MINDROOM_SANDBOX_RUNNER_PORT", port_env)
    calls: list[tuple[object, dict[str, object]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))

    sandbox_runner_app._main()

    [(app, kwargs)] = calls
    assert app is sandbox_runner_app.app
    assert kwargs["host"] == "0.0.0.0"  # noqa: S104
    assert kwargs["port"] == port
    assert kwargs["log_config"] == sandbox_runner_app._uvicorn_log_config()


def test_platform_backend_kubectl_matches_target_architecture() -> None:
    """The SaaS provisioner image must work on both amd64 and arm64 clusters."""
    text = _PLATFORM_BACKEND_DOCKERFILE.read_text(encoding="utf-8")

    assert "ARG TARGETARCH=amd64" in text
    assert "linux/${TARGETARCH}/kubectl" in text
    assert "linux/amd64/kubectl" not in text


def test_platform_frontend_skips_puppeteer_browser_download() -> None:
    """Production frontend builds should not download the dev screenshot browser."""
    text = _PLATFORM_FRONTEND_DOCKERFILE.read_text(encoding="utf-8")

    assert "PUPPETEER_SKIP_DOWNLOAD=true" in text

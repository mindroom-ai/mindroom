"""Exercise the kind image preparation script without building real images."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.process_helpers import with_sigterm_wait

_ROOT = Path(__file__).resolve().parents[1]
_DOCKERFILES = {
    "platform-frontend": "saas-platform/Dockerfile.platform-frontend",
    "platform-backend": "saas-platform/Dockerfile.platform-backend",
    "mindroom": "local/instances/deploy/Dockerfile.mindroom",
    "mindroom-minimal": "local/instances/deploy/Dockerfile.mindroom-minimal",
}
_IMAGES = {name: f"ghcr.io/mindroom-ai/{name}:latest" for name in (*_DOCKERFILES, "mindroom-tuwunel")}
_FAKE_TOOL = with_sigterm_wait("""
import json
import os
import sys
import time
from pathlib import Path

state = Path(os.environ["SMOKE_TEST_STATE"])
mode = os.environ["SMOKE_TEST_MODE"]
script_pid = int(os.environ["SMOKE_TEST_SCRIPT_PID"])
tool = Path(sys.argv[0]).name
args = sys.argv[1:]
with (state / "calls.jsonl").open("a") as calls:
    print(json.dumps(args), file=calls)


def model_plugin():
    # Model a CLI that waits for its plugin to stop rather than handling TERM itself.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if child := os.fork():
        _, status = os.waitpid(child, 0)
        sys.exit(os.waitstatus_to_exitcode(status))


def stop_job(name):
    (state / f"{name}.stopped").touch()
    sys.exit(143)


def wait_for_cleanup(name):
    arm_sigterm_timeout(5)()  # Don't leave a fake job behind if cleanup regresses.
    stop_job(name)


def cancel_archive(stage):
    if mode == f"cancel-{stage}":
        model_plugin()
        block_sigterm()
        os.kill(script_pid, int(os.environ["SMOKE_TEST_SIGNAL"]))
        wait_for_cleanup(stage)


def await_started(*names):
    deadline = time.monotonic() + 5
    while not all((state / f"{name}.started").exists() for name in names):
        if time.monotonic() > deadline:
            sys.exit(f"phases did not start in parallel: {names}")
        time.sleep(0.01)


def phase(name, *, after=(), alongside=()):
    assert all((state / f"{other}.done").exists() for other in after), (name, after)
    print(f"start {name}", flush=True)
    detached = state / f"{name}.detached"
    owns_docker_resources = name in {"compose", "sandbox", "platform"}
    if owns_docker_resources:
        detached.touch()
    if mode == "smoke-cancel" and name == "shell-reach":
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        # A peer may cancel us as soon as this file exists, so cleanup must already be armed.
        (state / f"{name}.started").touch()
        await_started(*alongside)
        if mode == "smoke-cancel" and name in {"instance", "compose", "shell-reach"}:
            if name == "instance":
                os.kill(script_pid, signal.SIGTERM)
            signal.alarm(10)
            signal.pause()
        if (mode, name) in {
            ("smoke-fail-load", "sandbox"), ("smoke-fail-load", "platform"),
            ("smoke-fail-install", "compose"), ("smoke-fail-compose", "instance"),
        }:
            await_started("release")
        print(f"end {name}", file=sys.stderr)
        if mode == f"smoke-fail-{name}":
            sys.exit(23)
        (state / f"{name}.done").touch()
    finally:
        if owns_docker_resources:
            if mode == "smoke-cancel" and name == "compose":
                # Model a slow Compose down before the detached network is removed.
                time.sleep(1.3)
            detached.unlink()
            (state / f"{name}.cleaned").touch()


image_names = ("platform-frontend", "platform-backend", "mindroom", "mindroom-minimal", "mindroom-tuwunel")
in_smoke = mode.startswith("smoke")
if tool == "kind" and args[:2] == ["create", "cluster"]:
    assert args[args.index("--config") + 1].endswith("/kind-config-smoke.yaml")
    phase("kind-create", alongside=image_names)
elif tool == "kind" and args[:2] == ["delete", "cluster"]:
    pass
elif tool == "kubectl":
    if args[:2] == ["rollout", "status"]:
        phase("kind-ready", alongside=("save",))
elif tool == "helm":
    if args[0] == "upgrade":
        peers = ("shell-reach", "compose") if mode == "smoke-fail-install" else ("shell-reach",)
        phase("install", after=("load",), alongside=peers)
elif tool == "uv":
    assert args == ["build", "--wheel"]
    phase("wheel", after=image_names, alongside=("load",))
elif tool == "python":
    assert args[0] == "-m"
    module = args[1].rsplit(".", 1)[-1]
    if module == "smoke_mindroom_stack":
        assert args[-1] == "stack-checkout"
        assert int(os.environ["STACK_SYNAPSE_PORT"]) != 18008
        assert int(os.environ["STACK_MINDROOM_PORT"]) != 18765
        peers = () if mode == "smoke-fail-install" else ("instance",)
        phase("compose", after=("save", "wheel", "sandbox", "platform"), alongside=peers)
    elif module == "smoke_tailnet_ssh_worker":
        peers = ("compose",) if mode == "smoke-fail-install" else ("instance", "compose")
        phase("shell-reach", after=("load",), alongside=peers)
    elif module == "smoke_instance":
        phase("instance", after=("install", "platform"), alongside=("compose", "shell-reach"))
    else:
        name = {"smoke_platform_images": "platform", "smoke_local_instance_sandbox": "sandbox"}[module]
        after = (*image_names, "save", "probe-mindroom", "probe-mindroom-minimal") if name == "sandbox" else image_names
        phase(name, after=after, alongside=("load",))
elif args[0] == "run":
    assert args[-2:] == ["mindroom", "version"]
    phase(f"probe-{args[2].rsplit('/', 1)[-1].split(':')[0]}", after=image_names, alongside=("save",))
elif args[0] == "version":
    print("linux/arm64")
elif args[:2] == ["image", "save"]:
    Path(args[args.index("--output") + 1]).touch()
    cancel_archive("save")
    if in_smoke:
        phase("save", after=image_names)
elif args[:2] == ["load", "image-archive"]:
    assert Path(args[2]).is_file()
    cancel_archive("load")
    if in_smoke:
        phase("load", after=("kind-ready", "save"), alongside=("sandbox", "platform"))
else:
    image = args[args.index("-t") + 1] if "-t" in args else args[-1]
    name = image.rsplit("/", 1)[-1].split(":")[0]
    print(f"start {name}", flush=True)

    if mode == "cancel-build":
        if name == "platform-frontend":
            model_plugin()
        block_sigterm()
    else:
        signal.signal(signal.SIGTERM, lambda *_: stop_job(name))
    (state / f"{name}.started").touch()
    # A barrier, not a timing threshold: no job can finish until all five have started.
    await_started(*image_names)
    if mode == "cancel-build":
        if name == "mindroom-tuwunel":
            os.kill(script_pid, int(os.environ["SMOKE_TEST_SIGNAL"]))
        wait_for_cleanup(name)
    if in_smoke:
        await_started("kind-create")
    (state / f"{name}.done").touch()
    print(f"end {name}", file=sys.stderr)
    if mode == "failure" and name == "platform-backend":
        print("synthetic build failure", file=sys.stderr)
        sys.exit(17)
""")


def _fake_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> Path:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for name in ("docker", "kind", "kubectl", "helm", "uv", "python"):
        command = tmp_path / name
        command.write_text(f"#!{sys.executable}\n{_FAKE_TOOL}", encoding="utf-8")
        command.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("SMOKE_TEST_STATE", str(tmp_path))
    monkeypatch.setenv("SMOKE_TEST_MODE", mode)
    monkeypatch.setenv("TUWUNEL_IMAGE", _IMAGES["mindroom-tuwunel"])
    for flag in ("BUILD_PLATFORM_IMAGES", "BUILD_MINDROOM_IMAGES"):
        monkeypatch.setenv(flag, "0" if mode == "pull" else "1")
    monkeypatch.delenv("USE_DOCKER_BUILDX", raising=False)
    if mode in {"buildx", "cache", "buildx-cache", "cancel-build"}:
        monkeypatch.setenv("USE_DOCKER_BUILDX", "0" if mode == "cache" else "1")
    if mode in {"cache", "buildx-cache"}:
        monkeypatch.setenv("DOCKER_BUILD_CACHE_REGISTRY_TAG", "buildcache-test")
    else:
        monkeypatch.delenv("DOCKER_BUILD_CACHE_REGISTRY_TAG", raising=False)
    return scratch


def _script_command(*args: str) -> list[str]:
    return [
        sys.executable,
        "-c",
        """\
import os, signal, sys

# Bash cannot trap signals ignored on entry, and exec preserves the signal mask.
cancel_signals = {signal.SIGHUP, signal.SIGINT, signal.SIGTERM}
for sig in cancel_signals:
    signal.signal(sig, signal.SIG_DFL)
signal.pthread_sigmask(signal.SIG_UNBLOCK, cancel_signals)
os.environ['SMOKE_TEST_SCRIPT_PID'] = str(os.getpid())
os.execvp('bash', ['bash', *sys.argv[1:]])
""",
        "cluster/k8s/kind/build_load_images.sh",
        *args,
    ]


def _run_script(*args: str, inherited_hup: str | None = None) -> subprocess.CompletedProcess[str]:
    command = _script_command(*args)
    if inherited_hup is not None:
        command = [
            sys.executable,
            "-c",
            """\
import os, signal, sys

if sys.argv[1] == 'ignored':
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
else:
    signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGHUP})
os.execv(sys.argv[2], sys.argv[2:])
""",
            inherited_hup,
            *command,
        ]
    return subprocess.run(
        command,
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )


def _expected_image_jobs(mode: str) -> list[list[str]]:
    load = ["--load", "--platform", "linux/arm64"]
    buildx = ["buildx", "build", *load]
    build = {
        "buildx": buildx,
        "cancel-build": buildx,
        "buildx-cache": buildx,
        "cache": ["buildx", "build", "--builder", "default", *load],
    }.get(mode, ["build"])
    jobs = []
    for name, image in _IMAGES.items():
        if mode == "pull" or name not in _DOCKERFILES:
            jobs.append(["pull", image])
            continue
        cache = []
        if mode in {"cache", "buildx-cache"}:
            cache = ["--cache-from", f"type=registry,ref=ghcr.io/mindroom-ai/{name}:buildcache-test"]
        jobs.append([*build, *cache, "-t", image, "-f", _DOCKERFILES[name], "."])
    return jobs


@pytest.mark.parametrize(
    ("mode", "cancel_signal", "inherited_hup"),
    [
        ("build", None, None),
        ("buildx", None, None),
        ("cache", None, None),
        ("buildx-cache", None, None),
        ("pull", None, None),
        ("failure", None, None),
        ("cancel-build", signal.SIGTERM, None),
        ("cancel-save", signal.SIGTERM, None),
        pytest.param("cancel-load", signal.SIGINT, None, id="cancel-load-2"),
        pytest.param("cancel-load", signal.SIGHUP, None, id="cancel-load-1"),
        ("cancel-load", signal.SIGHUP, "ignored"),
        ("cancel-load", signal.SIGHUP, "blocked"),
    ],
)
def test_build_load_images(
    mode: str,
    cancel_signal: signal.Signals | None,
    inherited_hup: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Start each image job together, then import one archive only on success."""
    scratch = _fake_tools(tmp_path, monkeypatch, mode)
    expected_status = 17 if mode == "failure" else 0
    if cancel_signal is not None:
        monkeypatch.setenv("SMOKE_TEST_SIGNAL", str(int(cancel_signal)))
        expected_status = 128 + cancel_signal

    result = _run_script(inherited_hup=inherited_hup)
    assert result.returncode == expected_status, result.stdout + result.stderr
    assert not list(scratch.iterdir()), "The temporary logs and archive must be cleaned up"
    stopped = {path.stem for path in tmp_path.glob("*.stopped")}
    if mode == "cancel-build":
        assert stopped == set(_IMAGES)
    else:
        for name in _IMAGES:
            assert f"start {name}\nend {name}\n" in result.stdout
        if cancel_signal is not None:
            assert stopped == {mode.removeprefix("cancel-")}

    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert calls[0] == ["version", "--format", "{{.Server.Os}}/{{.Server.Arch}}"]
    assert sorted(calls[1:6]) == sorted(_expected_image_jobs(mode))

    if mode == "failure":
        assert "synthetic build failure" in result.stdout
    if mode in {"failure", "cancel-build"}:
        assert not calls[6:], "Do not load any images if a build job failed or was cancelled"
        return

    save, *loads = calls[6:]
    archive = save[5]
    assert save == [
        "image",
        "save",
        "--platform",
        "linux/arm64",
        "--output",
        archive,
        *[image for name, image in _IMAGES.items() if name != "mindroom-minimal"],
    ]
    assert loads == ([] if mode == "cancel-save" else [["load", "image-archive", archive, "--name", "mindroom"]])


@pytest.mark.parametrize(
    ("mode", "status"),
    [("smoke", 0), ("smoke-cancel", 143)],
)
def test_smoke_stacks_overlap(mode: str, status: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Parallel stages meet their barriers without crossing image, port, or cluster prerequisites."""
    scratch = _fake_tools(tmp_path, monkeypatch, mode)
    result = _run_script("--smoke", "stack-checkout")
    assert result.returncode == status, result.stdout + result.stderr
    assert not list(scratch.iterdir())

    for name in ("kind-create", "kind-ready", "save", "load"):
        assert f"start {name}\nend {name}\n" in result.stdout
    for name in ("wheel", "probe-mindroom", "probe-mindroom-minimal", "sandbox", "platform", "install"):
        assert f"start {name}\nend {name}\n" in result.stdout
    if mode == "smoke-cancel":
        assert (tmp_path / "compose.cleaned").exists()
        assert not list(tmp_path.glob("*.detached"))
        assert "[shell-reach] Did not exit after cancellation; sent KILL." in result.stderr
    else:
        for name in ("shell-reach", "instance", "compose"):
            assert f"start {name}\nend {name}\n" in result.stdout


@pytest.mark.parametrize(
    ("stage", "job", "blocked", "not_started"),
    [
        ("load", "image-import", ("sandbox", "platform"), ("install", "shell-reach")),
        ("install", "platform-chart", ("compose",), ("instance",)),
        ("compose", "stack-compose", ("instance",), ()),
    ],
)
def test_reports_failure_before_draining_running_checks(
    stage: str,
    job: str,
    blocked: tuple[str, ...],
    not_started: tuple[str, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report the failed prerequisite promptly without killing checks that own Docker resources."""
    scratch = _fake_tools(tmp_path, monkeypatch, f"smoke-fail-{stage}")
    output, errors = tmp_path / "stdout", tmp_path / "stderr"
    with (
        output.open("w") as stdout,
        errors.open("w") as stderr,
        subprocess.Popen(_script_command("--smoke", "stack-checkout"), cwd=_ROOT, stdout=stdout, stderr=stderr) as proc,
    ):
        try:
            deadline = time.monotonic() + 4
            while f"[{job}] Failed (exit 23)" not in errors.read_text(encoding="utf-8"):
                assert proc.poll() is None, output.read_text(encoding="utf-8")
                assert time.monotonic() < deadline, output.read_text(encoding="utf-8")
                time.sleep(0.01)
            assert all((tmp_path / f"{name}.started").exists() for name in blocked)
            assert not any((tmp_path / f"{name}.done").exists() for name in blocked)
        finally:
            (tmp_path / "release.started").touch()
            try:
                status = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
    assert status == 23
    assert all((tmp_path / f"{name}.done").exists() for name in blocked)
    assert not any((tmp_path / f"{name}.started").exists() for name in not_started)
    assert not list(tmp_path.glob("*.detached"))
    assert not list(scratch.iterdir())
    assert output.read_text(encoding="utf-8").count(f"start {stage}\nend {stage}\n") == 1

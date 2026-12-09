"""Exercise the kind image preparation script without building real images."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_DOCKERFILES = {
    "platform-frontend": "saas-platform/Dockerfile.platform-frontend",
    "platform-backend": "saas-platform/Dockerfile.platform-backend",
    "mindroom": "local/instances/deploy/Dockerfile.mindroom",
    "mindroom-minimal": "local/instances/deploy/Dockerfile.mindroom-minimal",
}
_IMAGES = {name: f"ghcr.io/mindroom-ai/{name}:latest" for name in (*_DOCKERFILES, "mindroom-tuwunel")}
_FAKE_TOOL = """
import json
import os
import signal
import sys
import time
from pathlib import Path

state = Path(os.environ["SMOKE_TEST_STATE"])
mode = os.environ["SMOKE_TEST_MODE"]
args = sys.argv[1:]
with (state / "calls.jsonl").open("a") as calls:
    print(json.dumps(args), file=calls)

if args[0] == "version":
    print("linux/arm64")
elif args[:2] == ["image", "save"]:
    Path(args[args.index("--output") + 1]).touch()
elif args[:2] == ["load", "image-archive"]:
    assert Path(args[2]).is_file()
else:
    image = args[args.index("-t") + 1] if "-t" in args else args[-1]
    name = image.rsplit("/", 1)[-1].split(":")[0]
    print(f"start {name}", flush=True)

    if mode == "cancel" and name == "platform-frontend":
        # Model the Docker CLI waiting for its Buildx plugin to stop.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if child := os.fork():
            os.waitpid(child, 0)
            sys.exit(0)

    def stop(*_):
        (state / f"{name}.stopped").touch()
        sys.exit(143)

    signal.signal(signal.SIGTERM, stop)
    (state / f"{name}.started").touch()
    # A barrier, not a timing threshold: no job can finish until all five have started.
    deadline = time.monotonic() + 5
    while len(list(state.glob("*.started"))) < 5:
        if time.monotonic() > deadline:
            sys.exit("image jobs did not start in parallel")
        time.sleep(0.01)
    if mode == "cancel":
        if name == "mindroom-tuwunel":
            os.kill(os.getppid(), signal.SIGTERM)
        signal.alarm(10)  # Don't leave a fake job behind if cleanup regresses.
        signal.pause()
    print(f"end {name}", file=sys.stderr)
    if mode == "failure" and name == "platform-backend":
        print("synthetic build failure", file=sys.stderr)
        sys.exit(17)
"""


@pytest.mark.parametrize("mode", ["build", "pull", "failure", "cancel"])
def test_build_load_images(mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each image job together, then import one archive only on success."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    for name in ("docker", "kind"):
        command = tmp_path / name
        command.write_text(f"#!{sys.executable}\n{_FAKE_TOOL}", encoding="utf-8")
        command.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("SMOKE_TEST_STATE", str(tmp_path))
    monkeypatch.setenv("SMOKE_TEST_MODE", mode)
    monkeypatch.setenv("TUWUNEL_IMAGE", _IMAGES["mindroom-tuwunel"])
    monkeypatch.setenv("BUILD_PLATFORM_IMAGES", "0" if mode == "pull" else "1")
    monkeypatch.setenv("BUILD_MINDROOM_IMAGES", "0" if mode == "pull" else "1")

    result = subprocess.run(
        ["bash", "cluster/k8s/kind/build_load_images.sh"],
        cwd=_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    )
    expected_status = {"build": 0, "pull": 0, "failure": 17, "cancel": 143}[mode]
    assert result.returncode == expected_status, result.stdout + result.stderr
    assert not list(scratch.iterdir()), "The temporary logs and archive must be cleaned up"
    calls = [json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()]
    expected_jobs = [
        ["buildx", "build", "--load", "-t", image, "-f", _DOCKERFILES[name], "."]
        if mode != "pull" and name in _DOCKERFILES
        else ["pull", image]
        for name, image in _IMAGES.items()
    ]
    assert sorted(calls[:5]) == sorted(expected_jobs)
    if mode == "cancel":
        assert {path.stem for path in tmp_path.glob("*.stopped")} == set(_IMAGES)
    else:
        for name in _IMAGES:
            assert f"start {name}\nend {name}\n" in result.stdout

    if mode in {"build", "pull"}:
        _version, save, load = calls[5:]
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
        assert load == ["load", "image-archive", archive, "--name", "mindroom"]
    else:
        assert len(calls) == 5, "Do not load any images if a job failed or the script was cancelled"
        if mode == "failure":
            assert "synthetic build failure" in result.stdout

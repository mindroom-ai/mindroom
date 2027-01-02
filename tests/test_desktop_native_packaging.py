"""Native desktop helper packaging contract tests."""

# ruff: noqa: D103

from __future__ import annotations

import os
import plistlib
import runpy
import shlex
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def _fake_macos_bin(tmp_path: Path, machine: str) -> Path:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uname = fake_bin / "uname"
    fake_uname.write_text(f'#!/bin/sh\nif [ "$1" = -m ]; then echo {machine}; else echo Darwin; fi\n')
    fake_uname.chmod(0o755)
    return fake_bin


def test_helper_build_uses_arm64_python_and_wheels(tmp_path: Path) -> None:
    fake_bin = _fake_macos_bin(tmp_path, "arm64")
    argument_log = tmp_path / "arguments"
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        """#!/bin/sh
set -eu
: > "$ARGUMENT_LOG.$1"
log="$ARGUMENT_LOG.$1"
distpath=""
previous=""
for argument in "$@"; do
    printf '%s\\n' "$argument" >> "$log"
    if [ "$previous" = "--distpath" ]; then distpath="$argument"; fi
    previous="$argument"
done
[ -n "$distpath" ] || exit 0
mkdir -p "$distpath/MindRoom Desktop Helper.app/Contents/MacOS"
: > "$distpath/MindRoom Desktop Helper.app/Contents/MacOS/MindRoom Desktop Helper"
chmod +x "$distpath/MindRoom Desktop Helper.app/Contents/MacOS/MindRoom Desktop Helper"
""",
    )
    fake_uv.chmod(0o755)
    repository = Path(__file__).resolve().parents[1]
    output = tmp_path / "output"

    subprocess.run(
        [str(repository / "macos" / "build-desktop-helper.sh"), "--output", str(output)],
        check=True,
        env={
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "UV_BINARY": str(fake_uv),
            "ARGUMENT_LOG": str(argument_log),
        },
        capture_output=True,
        text=True,
    )

    sync_arguments = argument_log.with_suffix(".sync").read_text().splitlines()
    assert sync_arguments == [
        "sync",
        "--locked",
        "--project",
        str(repository),
        "--only-group",
        "desktop-helper",
        "--python",
        "cpython-3.13-macos-aarch64-none",
        "--python-platform",
        "aarch64-apple-darwin",
    ]
    # --project makes uv read the repository's pinned build constraints from any working directory.
    assert argument_log.with_suffix(".pip").read_text().splitlines() == [
        "pip",
        "install",
        "--project",
        str(repository),
        "--python",
        str(output / "environment/bin/python"),
        "--no-deps",
        "--editable",
        str(repository),
    ]
    arguments = argument_log.with_suffix(".run").read_text().splitlines()
    assert arguments[:8] == [
        "run",
        "--no-project",
        "--python",
        str(output / "environment/bin/python"),
        "python",
        "-m",
        "PyInstaller",
        "--clean",
    ]
    assert arguments[-1] == str(repository / "macos" / "MindRoomDesktopHelper.spec")


@pytest.mark.parametrize("script", ["build-desktop-helper.sh", "build-macos-app.sh"])
def test_macos_builds_reject_intel_hosts(tmp_path: Path, script: str) -> None:
    fake_bin = _fake_macos_bin(tmp_path, "x86_64")
    repository = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [str(repository / "macos" / script)],
        check=False,
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "UV_BINARY": "/bin/false"},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "must be built natively on an Apple silicon Mac" in result.stderr


def test_app_build_rejects_intel_uv(tmp_path: Path) -> None:
    fake_bin = _fake_macos_bin(tmp_path, "arm64")
    for tool, script in {
        "swift": "exit 0",
        "xcrun": "exit 0",
        "xcodebuild": "echo 'Xcode 26.0'",
        "lipo": '[ "$2" = -verify_arch ] && [ "$3" = arm64 ] && exit 1; exit 2',
    }.items():
        (fake_bin / tool).write_text(f"#!/bin/sh\n{script}\n")
        (fake_bin / tool).chmod(0o755)
    intel_uv = fake_bin / "uv"
    intel_uv.write_text("#!/bin/sh\n")
    intel_uv.chmod(0o755)
    repository = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [str(repository / "macos" / "build-macos-app.sh")],
        check=False,
        env={**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "UV_BINARY": str(intel_uv)},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert f"The bundled uv must support Apple silicon: {intel_uv}" in result.stderr


def test_helper_spec_supplies_build_version_for_plist_stamping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Execute the spec and require the build-version key consumed by PlistBuddy Set."""
    spec = Path(__file__).resolve().parents[1] / "macos" / "MindRoomDesktopHelper.spec"
    hooks = SimpleNamespace(
        collect_all=lambda _name: ([], [], []),
        collect_submodules=lambda _name: [],
        copy_metadata=lambda _name: [],
    )
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks)
    bundle = Mock()
    runpy.run_path(
        str(spec),
        init_globals={
            "SPECPATH": str(spec.parent),
            "Analysis": Mock(return_value=SimpleNamespace(pure=[], scripts=[], binaries=[], datas=[])),
            "PYZ": Mock(),
            "EXE": Mock(),
            "COLLECT": Mock(),
            "BUNDLE": bundle,
        },
    )
    # PyInstaller 6.16 supplies the short version itself, but not this build key.
    info = plistlib.loads(plistlib.dumps(bundle.call_args.kwargs["info_plist"]))
    assert isinstance(info["CFBundleVersion"], str)
    assert info["CFBundleVersion"].isdigit()


def test_release_workflow_publishes_signed_desktop_helper_tarball_and_sha256() -> None:
    """Release workflow archives the signed notarized helper bundle, checksums it, and uploads both."""
    workflow_path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "release.yml"
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    steps = workflow["jobs"]["build_macos_app"]["steps"]

    def _locate(needle: str) -> tuple[int, int, str]:
        for index, step in enumerate(steps):
            run_script = step.get("run", "")
            offset = run_script.find(needle)
            if offset != -1:
                return index, offset, run_script
        msg = f"Did not find {needle!r} in build_macos_app steps"
        raise AssertionError(msg)

    build_pos = _locate("NOTARIZE=1 macos/build-macos-app.sh --dmg")
    helper_path = "dist/macos/MindRoom.app/Contents/Helpers/MindRoom Desktop Helper.app"
    verify_pos = _locate(f'macos/verify-desktop-helper.sh "{helper_path}"')
    validate_pos = _locate(f'xcrun stapler validate "{helper_path}"')
    tar_command = (
        "tar -C dist/macos/MindRoom.app/Contents/Helpers "
        '-czf dist/macos/MindRoom-Desktop-Helper-arm64.tar.gz "MindRoom Desktop Helper.app"'
    )
    tar_pos = _locate(tar_command)
    checksum_command = (
        "cd dist/macos && "
        "shasum -a 256 MindRoom-Desktop-Helper-arm64.tar.gz "
        "> MindRoom-Desktop-Helper-arm64.tar.gz.sha256"
    )
    checksum_pos = _locate(checksum_command)
    upload_pos = _locate("gh release upload")

    assert build_pos[:2] < verify_pos[:2] < validate_pos[:2] < tar_pos[:2] < checksum_pos[:2] < upload_pos[:2]

    upload_tokens = shlex.split(upload_pos[2].replace("\\\n", " "))
    assert "dist/macos/MindRoom.dmg" in upload_tokens
    assert "dist/macos/MindRoom.zip" in upload_tokens
    assert "dist/macos/MindRoom-Desktop-Helper-arm64.tar.gz" in upload_tokens
    assert "dist/macos/MindRoom-Desktop-Helper-arm64.tar.gz.sha256" in upload_tokens


def test_dmg_notarization_staples_nested_helper_before_parent_app() -> None:
    """Staple and validate all release artifacts and verify the modified signed app."""
    script = Path(__file__).resolve().parents[1] / "macos" / "build-macos-app.sh"
    source = script.read_text(encoding="utf-8")
    notarize = source.split("\nnotarize_dmg() {\n", 1)[1].split("\n}", 1)[0]
    commands = [
        'local helper_path="$3"',
        'xcrun notarytool submit "$dmg_path"',
        'xcrun stapler staple "$helper_path"',
        'xcrun stapler validate "$helper_path"',
        'xcrun stapler staple "$app_path"',
        'xcrun stapler validate "$app_path"',
        'codesign --verify --deep --strict "$app_path"',
        'xcrun stapler staple "$dmg_path"',
        'xcrun stapler validate "$dmg_path"',
    ]
    positions = [notarize.index(command) for command in commands]
    assert positions == sorted(positions)
    assert 'notarize_dmg "$DMG_PATH" "$APP_DIR" "$HELPER_APP"' in source


def test_macos_app_resources_declare_apple_events_entitlement_and_usage_description() -> None:
    """App entitlements and Info.plist declare AppleEvents automation and JIT consistently with the helper spec."""
    resources = Path(__file__).resolve().parents[1] / "macos" / "MindRoom" / "Resources"
    entitlements = plistlib.loads((resources / "MindRoom.entitlements").read_bytes())
    info = plistlib.loads((resources / "Info.plist").read_bytes())

    assert entitlements["com.apple.security.automation.apple-events"] is True
    assert entitlements["com.apple.security.cs.allow-jit"] is True
    assert info["NSAppleEventsUsageDescription"] == "MindRoom controls only the applications you explicitly allow."


def test_desktop_helper_bundles_playwright_and_mindroom_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packaged macOS desktop helper includes playwright, mindroom.browser, and CI path triggers."""
    repository = Path(__file__).resolve().parents[1]
    pyproject = tomllib.loads((repository / "pyproject.toml").read_text(encoding="utf-8"))
    desktop_helper_deps = pyproject["dependency-groups"]["desktop-helper"]
    assert "playwright" in {canonicalize_name(Requirement(spec).name) for spec in desktop_helper_deps}

    collected_all: list[str] = []
    collected_submodules: list[str] = []

    def fake_collect_all(name: str) -> tuple[list[str], list[str], list[str]]:
        collected_all.append(name)
        return ([f"{name}-data"], [f"{name}-bin"], [f"{name}-hidden"])

    def fake_collect_submodules(name: str) -> list[str]:
        collected_submodules.append(name)
        return [f"{name}.sub"]

    hooks = SimpleNamespace(
        collect_all=fake_collect_all,
        collect_submodules=fake_collect_submodules,
        copy_metadata=lambda _name: [],
    )
    monkeypatch.setitem(sys.modules, "PyInstaller.utils.hooks", hooks)
    analysis = Mock(return_value=SimpleNamespace(pure=[], scripts=[], binaries=[], datas=[]))
    spec = repository / "macos" / "MindRoomDesktopHelper.spec"
    runpy.run_path(
        str(spec),
        init_globals={
            "SPECPATH": str(spec.parent),
            "Analysis": analysis,
            "PYZ": Mock(),
            "EXE": Mock(),
            "COLLECT": Mock(),
            "BUNDLE": Mock(),
        },
    )

    assert "mindroom.browser" in collected_submodules
    assert "mindroom.desktop" in collected_submodules
    assert "mindroom.matrix" in collected_submodules
    assert "playwright" in collected_all
    analysis_kwargs = analysis.call_args.kwargs
    assert "mindroom.browser.sub" in analysis_kwargs["hiddenimports"]
    assert "playwright-data" in analysis_kwargs["datas"]
    assert "playwright-bin" in analysis_kwargs["binaries"]
    assert "playwright-hidden" in analysis_kwargs["hiddenimports"]

    workflow = yaml.safe_load((repository / ".github" / "workflows" / "macos-tests.yml").read_text(encoding="utf-8"))
    on_triggers = workflow.get("on", workflow.get(True))
    assert "src/mindroom/browser/**" in on_triggers["pull_request"]["paths"]
    assert "src/mindroom/browser/**" in on_triggers["push"]["paths"]


def test_smoke_desktop_helper_verifies_unpaired_and_cdp_playwright_runtime(tmp_path: Path) -> None:
    """smoke-desktop-helper.py validates extension bundle, Native Messaging CLI, unpaired status, and CDP runtime."""
    import shutil  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    repository = Path(__file__).resolve().parents[1]
    helper_app = tmp_path / "MindRoom Desktop Helper.app"
    helper_exe = helper_app / "Contents" / "MacOS" / "MindRoom Desktop Helper"
    helper_exe.parent.mkdir(parents=True)
    ext_resources = helper_app / "Contents" / "Resources" / "browser-extension"
    ext_resources.mkdir(parents=True)
    shutil.copy2(
        repository / "src" / "mindroom" / "desktop" / "browser_extension" / "manifest.json",
        ext_resources / "manifest.json",
    )
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="mr-smoke-") as sock_dir:
        isolated_socket = str(Path(sock_dir) / "relay.sock")
        helper_exe.write_text(
            f"""#!{sys.executable}
import argparse, asyncio, os, sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, {str(repository / "src")!r})
os.environ.setdefault("MINDROOM_BROWSER_RELAY_SOCKET", {isolated_socket!r})
from mindroom.desktop.native_entry import _dispatch_native_messaging_argv

if (shim_rc := _dispatch_native_messaging_argv(sys.argv[1:])) is not None:
    sys.exit(shim_rc)

from mindroom.constants import resolve_runtime_paths
from mindroom.desktop.native_host import run_native_stdio

parser = argparse.ArgumentParser()
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--storage-path", type=Path)
args = parser.parse_args()
runtime_paths = resolve_runtime_paths(config_path=args.config, storage_path=args.storage_path)
fake_perms = {{
    "accessibility": {{"state": "granted", "can_request": True, "recovery": None}},
    "screen_recording": {{"state": "granted", "can_request": True, "recovery": None}},
    "gui_permissions_ready": True,
}}
with patch("mindroom.desktop.native_host._permission_status", return_value=fake_perms):
    asyncio.run(run_native_stdio(runtime_paths, helper_version="0.0.0"))
""",
            encoding="utf-8",
        )
        helper_exe.chmod(0o755)

        result = subprocess.run(
            [sys.executable, str(repository / "macos" / "smoke-desktop-helper.py"), str(helper_app)],
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 0, result.stderr + result.stdout
    assert (
        "Verified helper startup, extension bundle, Native Messaging shim, status, and clean EOF shutdown."
        in result.stdout
    )

"""Tests for the custom Hatch frontend build hook."""

import importlib
import subprocess
import sys
import tomllib
import types
from pathlib import Path

import pytest
from hatchling.builders.wheel import WheelBuilder
from packaging.requirements import Requirement
from packaging.version import Version


@pytest.fixture
def hatch_build_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Import ``hatch_build`` with a stub Hatchling interface."""
    interface_module = types.ModuleType("hatchling.builders.hooks.plugin.interface")
    interface_module.BuildHookInterface = type("BuildHookInterface", (), {})

    monkeypatch.setitem(sys.modules, "hatchling", types.ModuleType("hatchling"))
    monkeypatch.setitem(sys.modules, "hatchling.builders", types.ModuleType("hatchling.builders"))
    monkeypatch.setitem(sys.modules, "hatchling.builders.hooks", types.ModuleType("hatchling.builders.hooks"))
    monkeypatch.setitem(
        sys.modules,
        "hatchling.builders.hooks.plugin",
        types.ModuleType("hatchling.builders.hooks.plugin"),
    )
    monkeypatch.setitem(sys.modules, "hatchling.builders.hooks.plugin.interface", interface_module)
    sys.modules.pop("hatch_build", None)
    return importlib.import_module("hatch_build")


def test_get_output_dir_for_standard_build_stays_out_of_dist(
    hatch_build_module: types.ModuleType,
    tmp_path: Path,
) -> None:
    """Wheel builds should not leave non-package artifacts in the publish directory."""
    build_dir = tmp_path / "dist"

    output_dir = hatch_build_module._get_output_dir(tmp_path / "frontend", str(build_dir), "standard")

    assert output_dir == tmp_path / ".frontend-build" / "frontend-dist"
    assert output_dir.parent != build_dir


def test_editable_build_skips_frontend_build_even_when_bun_is_available(
    hatch_build_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Editable installs should not build bundled dashboard assets."""
    frontend_dir = tmp_path / "frontend"
    frontend_dir.mkdir()
    hook = hatch_build_module.FrontendBuildHook()
    hook.target_name = "wheel"
    hook.root = str(tmp_path)
    hook.directory = str(tmp_path / "dist")
    build_calls: list[tuple[Path, Path, str]] = []

    def fake_build_frontend(frontend: Path, output: Path, bun: str) -> None:
        build_calls.append((frontend, output, bun))

    monkeypatch.setattr(
        hatch_build_module.shutil,
        "which",
        lambda name: "/usr/local/bin/bun" if name == "bun" else None,
    )
    monkeypatch.setattr(hatch_build_module, "_build_frontend", fake_build_frontend)

    hook.initialize("editable", {})

    assert build_calls == []


def test_editable_build_env_opt_in_builds_repo_frontend_dist(
    hatch_build_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Editable installs should build frontend/dist when explicitly requested."""
    frontend_dir = tmp_path / "frontend"
    frontend_dir.mkdir()
    hook = hatch_build_module.FrontendBuildHook()
    hook.target_name = "wheel"
    hook.root = str(tmp_path)
    hook.directory = str(tmp_path / "dist")
    build_calls: list[tuple[Path, Path, str]] = []
    build_data: dict[str, object] = {}

    def fake_build_frontend(frontend: Path, output: Path, bun: str) -> None:
        build_calls.append((frontend, output, bun))

    monkeypatch.setenv(hatch_build_module._BUILD_FRONTEND_ENV, "1")
    monkeypatch.setattr(
        hatch_build_module.shutil,
        "which",
        lambda name: "/usr/local/bin/bun" if name == "bun" else None,
    )
    monkeypatch.setattr(hatch_build_module, "_installed_bun_version", lambda _bun: "1.4.3")
    monkeypatch.setattr(hatch_build_module, "_build_frontend", fake_build_frontend)

    hook.initialize("editable", build_data)

    assert build_calls == [(frontend_dir, frontend_dir / "dist", "/usr/local/bin/bun")]
    assert build_data == {}


def test_editable_build_env_opt_in_requires_bun(
    hatch_build_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An explicit editable frontend build should fail rather than skip missing Bun."""
    (tmp_path / "frontend").mkdir()
    hook = hatch_build_module.FrontendBuildHook()
    hook.target_name = "wheel"
    hook.root = str(tmp_path)
    hook.directory = str(tmp_path / "dist")

    monkeypatch.setenv(hatch_build_module._BUILD_FRONTEND_ENV, "1")
    monkeypatch.setattr(hatch_build_module.shutil, "which", lambda _name: None)

    with pytest.raises(RuntimeError, match="MINDROOM_BUILD_FRONTEND=1"):
        hook.initialize("editable", {})


@pytest.mark.parametrize(
    ("bun_version", "builds"),
    [("1.3.14", False), ("1.4.0-canary.20260820.1", True), ("1.10.0", True)],
)
def test_wheel_build_names_the_bun_version_the_lockfile_needs(
    hatch_build_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bun_version: str,
    builds: bool,
) -> None:
    """A Bun too old for the frontend lockfile should fail with the version it needs instead of a lockfile error."""
    (tmp_path / "frontend").mkdir()
    hook = hatch_build_module.FrontendBuildHook()
    hook.target_name = "wheel"
    hook.root = str(tmp_path)
    hook.directory = str(tmp_path / "dist")
    build_calls: list[str] = []

    monkeypatch.setattr(hatch_build_module.shutil, "which", lambda _name: "/usr/local/bin/bun")
    monkeypatch.setattr(hatch_build_module, "_installed_bun_version", lambda _bun: bun_version)
    monkeypatch.setattr(hatch_build_module, "_build_frontend", lambda _frontend, _output, bun: build_calls.append(bun))

    if builds:
        hook.initialize("standard", {})
        assert build_calls == ["/usr/local/bin/bun"]
    else:
        with pytest.raises(RuntimeError, match=r"needs Bun 1\.4 or newer, but /usr/local/bin/bun is Bun 1\.3\.14"):
            hook.initialize("standard", {})
        assert build_calls == []


def test_run_command_retries_once_before_succeeding(
    hatch_build_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Transient subprocess failures should be retried before surfacing."""
    calls = {"count": 0}
    sleeps: list[float] = []

    def fake_run(cmd: list[str], *, check: bool, cwd: Path) -> None:
        assert check is True
        assert cwd == tmp_path
        calls["count"] += 1
        if calls["count"] == 1:
            raise subprocess.CalledProcessError(returncode=1, cmd=cmd)

    monkeypatch.setattr(hatch_build_module.subprocess, "run", fake_run)
    monkeypatch.setattr(hatch_build_module.time, "sleep", lambda seconds: sleeps.append(seconds))

    hatch_build_module._run_command(
        ["bun", "install", "--frozen-lockfile"],
        cwd=tmp_path,
        retries=2,
        retry_delay_seconds=0.25,
    )

    assert calls["count"] == 2
    assert sleeps == [0.25]


def test_build_frontend_retries_bun_install_only(
    hatch_build_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Only the network-dependent bun install step should use retries."""
    frontend_dir = tmp_path / "frontend"
    output_dir = tmp_path / "frontend-dist"
    frontend_dir.mkdir()

    calls: list[tuple[list[str], Path, int, float]] = []

    def fake_run_command(
        cmd: list[str],
        *,
        cwd: Path,
        retries: int = 1,
        retry_delay_seconds: float = 0.0,
    ) -> None:
        calls.append((cmd, cwd, retries, retry_delay_seconds))

    monkeypatch.setattr(hatch_build_module, "_run_command", fake_run_command)

    hatch_build_module._build_frontend(frontend_dir, output_dir, "/usr/local/bin/bun")

    assert calls == [
        (
            ["/usr/local/bin/bun", "install", "--frozen-lockfile"],
            frontend_dir,
            hatch_build_module._BUN_INSTALL_MAX_ATTEMPTS,
            hatch_build_module._BUN_INSTALL_RETRY_DELAY_SECONDS,
        ),
        (["/usr/local/bin/bun", "run", "tsc"], frontend_dir, 1, 0.0),
        (
            ["/usr/local/bin/bun", "run", "vite", "build", "--outDir", str(output_dir)],
            frontend_dir,
            1,
            0.0,
        ),
        (
            [
                "/usr/local/bin/bun",
                "run",
                "vite",
                "build",
                "--config",
                "vite.connections.config.ts",
                "--outDir",
                str(output_dir / "connections"),
            ],
            frontend_dir,
            1,
            0.0,
        ),
    ]


def test_build_frontend_rejects_git_lfs_pointer_assets(
    hatch_build_module: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Wheel builds must fail instead of bundling unresolved Git LFS pointers."""
    frontend_dir = tmp_path / "frontend"
    output_dir = tmp_path / "frontend-dist"
    frontend_dir.mkdir()

    def fake_run_command(
        cmd: list[str],
        **_run_kwargs: object,
    ) -> None:
        if cmd[-2:] == ["--outDir", str(output_dir)]:
            output_dir.mkdir(exist_ok=True)
            (output_dir / "favicon.png").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
                "oid sha256:4aab59a2761edf3b65c4f82cd0a0f13cb0ab782a4c1ef345034d1f9724cec4f1\n"
                "size 685151\n",
            )

    monkeypatch.setattr(hatch_build_module, "_run_command", fake_run_command)

    with pytest.raises(RuntimeError, match="Run git lfs pull before building"):
        hatch_build_module._build_frontend(frontend_dir, output_dir, "/usr/local/bin/bun")


def test_dashboard_shell_uses_canonical_logo_exports() -> None:
    """The installed dashboard uses the SVG mark and generated PNG favicon."""
    repo_root = Path(__file__).resolve().parents[1]

    assert 'href="/favicon.png"' in (repo_root / "frontend/index.html").read_text()
    assert 'src="/logo.svg"' in (repo_root / "frontend/src/App.tsx").read_text()
    assert not (repo_root / "frontend/public/logo.png").exists()
    assert not (repo_root / "frontend/public/logo-square.png").exists()


def test_wheel_bundles_skills_without_duplicate_docs_or_avatar_assets() -> None:
    """Hatchling ships page references, task maps and pieces, but not the repo-only corpus or avatars."""
    repo_root = Path(__file__).resolve().parents[1]
    builder = WheelBuilder(str(repo_root))
    included = {Path(file.distribution_path).as_posix() for file in builder.recurse_included_files()}
    docs = "mindroom/_bundled_skills/mindroom-docs"
    references = repo_root / "skills/mindroom-docs/references"
    pages = list(references.glob("page__*.md"))

    assert pages
    assert (references / "llms-full.txt").is_file()
    assert f"{docs}/references/llms-full.txt" not in included
    assert not any(path.startswith(("avatars/", "mindroom/avatars/")) for path in included)
    assert {
        "mindroom/__init__.py",
        "mindroom/custom_tools/ui_destinations_catalog_v1.json",
        "mindroom/memory/_mem0_2_2_1_extraction.txt",
        "mindroom/memory/_mem0_LICENSE.txt",
        "mindroom/_bundled_skills/agent-conversations/SKILL.md",
        f"{docs}/SKILL.md",
        f"{docs}/references/llms.txt",
        f"{docs}/references/reference-index.md",
        f"{docs}/references/page__cli__index.md",
        f"{docs}/references/page__cli__config.md",
        f"{docs}/references/page__plugins__install-configure-update.md",
        *(f"{docs}/references/{page.name}" for page in pages),
    } <= included


def test_runtime_dependency_requires_released_durable_nio() -> None:
    """The wheel pins NIO 1.5.2.

    This release adds ``encrypted_to_device(..., volatile=True)``, which every
    HTTP-over-Matrix reply and catalog reply uses.
    """
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    dependencies = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    requirement = Requirement(
        next(dependency for dependency in dependencies if dependency.startswith("mindroom-nio")),
    )

    assert requirement.name == "mindroom-nio"
    assert requirement.extras == {"e2e"}
    assert requirement.url is None
    for older in (
        "0.40.0",
        "1.0.0", "1.0.1", "1.0.2", "1.0.3", "1.0.4", "1.0.5", "1.0.6", "1.0.7", "1.0.8", "1.0.9",
        "1.1.0", "1.1.1", "1.1.2", "1.1.3", "1.1.4", "1.1.5", "1.1.6",
        "1.2.0", "1.2.1",
        "1.3.0",
        "1.4.0", "1.4.1", "1.4.2", "1.4.3", "1.4.4", "1.4.5", "1.4.6", "1.4.7", "1.4.8", "1.4.9", "1.4.10", "1.4.11", "1.4.12", "1.4.13", "1.4.14",
        "1.5.0", "1.5.1",
    ):  # fmt: skip
        assert Version(older) not in requirement.specifier
    assert str(requirement.specifier) == "==1.5.2"
    assert Version("2.0.0") not in requirement.specifier

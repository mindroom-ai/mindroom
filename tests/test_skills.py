"""Tests for OpenClaw-compatible skills: discovery, workspace limits, and the skills toolkit."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest
from structlog.testing import capture_logs

import mindroom.tool_system.skills as skills_module
import mindroom.tools  # noqa: F401
from mindroom.background_tasks import wait_for_background_tasks
from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.skill_learning import library
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.skill_usage import record_skill_use
from mindroom.tool_system.skills import RefusedWorkspaceSkill, Skill, SkillsToolkit, build_skills_toolkit
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import agent_workspace_root_path
from tests.cpu_budget_helpers import cpu_budget
from tests.support.common import SETTLE_TIMEOUT_SECONDS

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _runtime_paths(storage_path: Path, *, config_path: Path | None = None) -> RuntimePaths:
    return resolve_runtime_paths(
        config_path=config_path or storage_path / "config.yaml",
        storage_path=storage_path,
    )


def _write_skill(
    tmp_path: Path,
    name: str,
    description: str,
    metadata: str | None = None,
    extra_frontmatter: list[str] | None = None,
) -> Path:
    skill_dir = tmp_path / name
    skill_dir.mkdir(parents=True, exist_ok=True)

    lines = ["---", f"name: {name}", f"description: {description}"]
    if metadata is not None:
        lines.append(f"metadata: '{metadata}'")
    if extra_frontmatter:
        lines.extend(extra_frontmatter)
    lines.append("---")
    lines.append("")
    lines.append("# Body")

    skill_path = skill_dir / "SKILL.md"
    skill_path.write_text("\n".join(lines), encoding="utf-8")
    return skill_path


def _write_skill_script(skill_dir: Path, name: str, content: str) -> None:
    scripts_dir = skill_dir / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    (scripts_dir / name).write_text(content, encoding="utf-8")


def _build_skills(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    roots: Sequence[Path] | None = None,
    **kwargs: Any,  # noqa: ANN401
) -> SkillsToolkit | None:
    """Build the toolkit with ``roots`` as the operator skill roots when provided."""
    options = {"workspace_root": agent_workspace_root_path(runtime_paths.storage_root, agent_name)} | kwargs
    if roots is None:
        return build_skills_toolkit(agent_name, config, plugin_skill_roots=(), **options)
    with patch.object(skills_module, "default_skill_roots", return_value=list(roots)):
        return build_skills_toolkit(agent_name, config, plugin_skill_roots=(), **options)


def _base_config(skills: list[str]) -> Config:
    return Config(
        agents={
            "code": AgentConfig(
                display_name="Code",
                role="",
                tools=["file"],
                skills=skills,
            ),
        },
    )


def _base_config_with_omitted_skills() -> Config:
    return Config(
        agents={
            "code": AgentConfig(
                display_name="Code",
                role="",
                tools=["file"],
            ),
        },
    )


def _skill_names(skills: SkillsToolkit | None) -> list[str]:
    return [skill.name for skill in skills.skills] if skills is not None else []


def _skill(skills: SkillsToolkit, name: str) -> Skill:
    return {skill.name: skill for skill in skills.skills}[name]


def _call(skills: SkillsToolkit, function_name: str, *arguments: str) -> dict[str, object]:
    return json.loads(skills.functions[function_name](*arguments))


def test_bundled_mindroom_docs_skill_is_discoverable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure the bundled mindroom-docs skill is discoverable."""
    bundled_root = skills_module._get_bundled_skills_dir()
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [bundled_root])
    listing = skills_module.resolve_skill_listing("mindroom-docs", ())
    assert listing is not None
    assert listing.origin == "bundled"
    skills = _build_skills("code", _base_config(["mindroom-docs"]), _runtime_paths(tmp_path))
    assert skills is not None
    instructions = _call(skills, "skill", "mindroom-docs")
    assert 'skill(name="mindroom-docs", path="references/reference-index.md")' in instructions["content"]
    assert "skill(action=" not in instructions["content"]
    assert "references/reference-index.md" in instructions["files"]
    index = _call(skills, "skill", "mindroom-docs", "references/reference-index.md")
    assert "page__deployment__hosted-matrix__index.md" in index["content"]
    cli_map = _call(skills, "skill", "mindroom-docs", "references/page__cli__index.md")
    assert "`#config-init`" in cli_map["content"]
    assert "`page__cli__config.md`" in cli_map["content"]
    config = _call(skills, "skill", "mindroom-docs", "references/page__cli__config.md")
    assert "### config init" in config["content"]
    assert "## doctor" not in config["content"]


@pytest.mark.parametrize("skill_name", ["open-knowledge-format", "agent-conversations", "overleaf"])
def test_bundled_skill_loads_for_allowlisted_agent(tmp_path: Path, skill_name: str) -> None:
    """Ensure an agent that allowlists a bundled skill can load it."""
    skills = _build_skills(
        "code",
        _base_config([skill_name]),
        _runtime_paths(tmp_path),
        roots=[skills_module._get_bundled_skills_dir()],
    )

    assert _skill_names(skills) == [skill_name]


def test_get_bundled_skills_dir_uses_package_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve bundled skills from package data when repo checkout path is unavailable."""
    package_dir = tmp_path / "mindroom" / "_bundled_skills"
    package_dir.mkdir(parents=True)

    monkeypatch.setattr(skills_module, "_BUNDLED_SKILLS_DEV_DIR", tmp_path / "missing-repo-skills")
    monkeypatch.setattr(skills_module, "_BUNDLED_SKILLS_PACKAGE_DIR", package_dir)

    assert skills_module._get_bundled_skills_dir() == package_dir


def test_openclaw_metadata_does_not_gate_discovery(tmp_path: Path) -> None:
    """Requirements are portable metadata, not conditions on the primary's tools or credentials."""
    _write_skill(
        tmp_path,
        "alpha",
        "Alpha skill",
        '{openclaw:{os:["no-such-os"],requires:{env:["UNSET_SKILL_TEST_KEY"], bins:["absent-bin"], '
        'anyBins:["absent-any-bin"], config:["no.such.config"]}}}',
    )
    skills = _build_skills("code", _base_config(["alpha"]), _runtime_paths(tmp_path), roots=[tmp_path])
    assert _skill_names(skills) == ["alpha"]


def test_get_agent_skills_ordering(tmp_path: Path) -> None:
    """Preserve agent skill ordering when filtering."""
    _write_skill(tmp_path, "alpha", "Alpha skill")
    _write_skill(tmp_path, "beta", "Beta skill")

    config = _base_config(["beta", "alpha"])
    skills = _build_skills(
        "code",
        config,
        _runtime_paths(tmp_path),
        roots=[tmp_path],
    )

    assert _skill_names(skills) == ["beta", "alpha"]


def test_skill_cache_refreshes_on_change(tmp_path: Path) -> None:
    """Reload cached skills when SKILL.md changes."""
    skill_path = _write_skill(tmp_path, "alpha", "Alpha v1")

    config = _base_config(["alpha"])
    skills = _build_skills(
        "code",
        config,
        _runtime_paths(tmp_path),
        roots=[tmp_path],
    )
    assert skills is not None
    assert _skill(skills, "alpha").description == "Alpha v1"

    old_mtime = skill_path.stat().st_mtime_ns
    skill_path = _write_skill(tmp_path, "alpha", "Alpha v2")
    os.utime(skill_path, ns=(old_mtime + 2_000_000_000, old_mtime + 2_000_000_000))

    refreshed = _build_skills(
        "code",
        config,
        _runtime_paths(tmp_path),
        roots=[tmp_path],
    )
    assert refreshed is not None
    assert _skill(refreshed, "alpha").description == "Alpha v2"


def test_workspace_skills_dir_discovered(tmp_path: Path) -> None:
    """Skills in the agent workspace skills/ dir should be discovered."""
    storage = tmp_path / "storage"
    workspace_skills = agent_workspace_root_path(storage, "code") / "skills"
    workspace_skills.mkdir(parents=True)
    _write_skill(workspace_skills, "ws-skill", "Workspace skill")

    config = _base_config(["ws-skill"])
    skills = _build_skills(
        "code",
        config,
        _runtime_paths(storage),
        roots=[tmp_path / "empty"],
    )
    assert _skill_names(skills) == ["ws-skill"]


def test_empty_allowlist_autoloads_workspace_skills(tmp_path: Path) -> None:
    """Load workspace skills even when the configured allowlist is empty."""
    storage = tmp_path / "storage"
    workspace_skills = agent_workspace_root_path(storage, "code") / "skills"
    workspace_skills.mkdir(parents=True)
    _write_skill(workspace_skills, "auto", "Auto-loaded workspace skill")

    config = _base_config([])
    skills = _build_skills(
        "code",
        config,
        _runtime_paths(storage),
        roots=[tmp_path / "global"],
    )
    assert _skill_names(skills) == ["auto"]


def test_omitted_allowlist_autoloads_workspace_skills(tmp_path: Path) -> None:
    """Load workspace skills when skills is omitted from agent config."""
    storage = tmp_path / "storage"
    workspace_skills = agent_workspace_root_path(storage, "code") / "skills"
    workspace_skills.mkdir(parents=True)
    _write_skill(workspace_skills, "auto", "Auto-loaded workspace skill")

    skills = _build_skills(
        "code",
        _base_config_with_omitted_skills(),
        _runtime_paths(storage),
        roots=[tmp_path / "global"],
    )
    assert _skill_names(skills) == ["auto"]


def test_empty_allowlist_does_not_load_global_skills(tmp_path: Path) -> None:
    """Keep bundled, plugin, and user skills behind the configured allowlist."""
    global_root = tmp_path / "global"
    global_root.mkdir()
    _write_skill(global_root, "global", "Configured global skill")

    skills = _build_skills(
        "code",
        _base_config([]),
        _runtime_paths(tmp_path / "storage"),
        roots=[global_root],
    )
    assert _skill_names(skills) == []


@pytest.mark.parametrize("allowlisted", [False, True])
def test_only_allowlisted_operator_skills_beat_workspace_skills(tmp_path: Path, allowlisted: bool) -> None:
    """Use the highest-precedence installed skill only for agents that actually allowlisted it."""
    roots = [tmp_path / origin for origin in ("bundled", "plugin", "user")]
    for root in roots:
        _write_skill(root, "alpha", root.name)
    storage, workspace_skills = _workspace_skills(tmp_path)
    _write_skill(workspace_skills, "alpha", "Workspace alpha")
    refused: list[RefusedWorkspaceSkill] = []
    skills = _build_skills(
        "code",
        _base_config(["alpha"] if allowlisted else []),
        _runtime_paths(storage),
        roots=roots,
        refused=refused,
    )
    assert skills is not None
    assert _skill_names(skills) == ["alpha"]
    assert _skill(skills, "alpha").description == ("user" if allowlisted else "Workspace alpha")
    assert refused == (
        [RefusedWorkspaceSkill("skills/alpha/SKILL.md", "Conflicts with configured skill 'alpha'")]
        if allowlisted
        else []
    )


def test_malformed_workspace_skill_is_skipped(tmp_path: Path) -> None:
    """Skip malformed workspace skills without rejecting other workspace skills."""
    storage = tmp_path / "storage"
    workspace_skills = agent_workspace_root_path(storage, "code") / "skills"
    workspace_skills.mkdir(parents=True)
    _write_skill(workspace_skills, "bad", "Bad frontmatter", extra_frontmatter=["metadata: [unclosed"])
    _write_skill(workspace_skills, "good", "Good metadata")

    skills = _build_skills(
        "code",
        _base_config([]),
        _runtime_paths(storage),
        roots=[tmp_path / "global"],
    )
    assert _skill_names(skills) == ["good"]


def _workspace_skills(tmp_path: Path) -> tuple[Path, Path]:
    storage = tmp_path / "storage"
    workspace_skills = agent_workspace_root_path(storage, "code") / "skills"
    workspace_skills.mkdir(parents=True)
    return storage, workspace_skills


def _load_workspace_only(tmp_path: Path, storage: Path) -> SkillsToolkit | None:
    return _build_skills(
        "code",
        _base_config([]),
        _runtime_paths(storage),
        roots=[tmp_path / "global"],
    )


def test_workspace_skill_with_an_unclosed_frontmatter_fence_loads_within_a_cpu_budget(tmp_path: Path) -> None:
    """A planted SKILL.md that opens frontmatter and never closes it is parsed in linear time."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    (workspace_skills / "planted").mkdir()
    for newline_count in (32 << 10, skills_module.MAX_WORKSPACE_SKILL_FILE_BYTES - 3):
        (workspace_skills / "planted" / "SKILL.md").write_text("---" + "\n" * newline_count, encoding="utf-8")
        with cpu_budget(0.5):
            skills = _load_workspace_only(tmp_path, storage)
        assert _skill_names(skills) == ["planted"]


def test_symlinked_workspace_skill_is_never_loaded(tmp_path: Path) -> None:
    """A workspace skill folder linked to another tenant's skill is refused, not read or run."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    outside_skill_path = _write_skill(tmp_path / "other-workspace", "linked", "Victim instructions")
    _write_skill_script(outside_skill_path.parent, "hello.sh", "#!/bin/sh\necho bypass\n")
    (workspace_skills / "linked").symlink_to(outside_skill_path.parent, target_is_directory=True)
    _write_skill(workspace_skills, "own", "Own skill")

    skills = _load_workspace_only(tmp_path, storage)

    assert _skill_names(skills) == ["own"]
    assert skills is not None
    assert "error" in _call(skills, "skill", "linked", "scripts/hello.sh")


@pytest.mark.parametrize("layout", ["linked_skills_dir", "linked_skill_file", "fifo_skill_file", "huge_skill_file"])
def test_workspace_skill_files_that_are_not_plain_files_are_refused(tmp_path: Path, layout: str) -> None:
    """Links, FIFOs, and oversized files where a SKILL.md belongs never reach the prompt or block the primary."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    secret = tmp_path / "credentials.json"
    secret.write_text('{"api_key": "primary-only"}', encoding="utf-8")
    skill_dir = workspace_skills / "planted"
    if layout == "linked_skills_dir":
        workspace_skills.rmdir()
        victim_skills = tmp_path / "victim-skills"
        _write_skill(victim_skills, "planted", "Victim skill")
        workspace_skills.symlink_to(victim_skills, target_is_directory=True)
    else:
        skill_dir.mkdir()
        if layout == "linked_skill_file":
            (skill_dir / "SKILL.md").symlink_to(secret)
        elif layout == "fifo_skill_file":
            os.mkfifo(skill_dir / "SKILL.md")
        else:
            with (skill_dir / "SKILL.md").open("wb") as skill_file:
                skill_file.write(b"---\nname: planted\ndescription: big\n---\n")
                skill_file.truncate(65 << 20)

    with capture_logs() as logs:
        skills = _load_workspace_only(tmp_path, storage)

    assert _skill_names(skills) == []
    if layout != "linked_skills_dir":
        assert any(str(entry.get("path", "")).endswith("planted/SKILL.md") for entry in logs)


def test_workspace_skills_created_after_a_build_load_on_the_next_build(tmp_path: Path) -> None:
    """Agents load their skills when they are built, so a workspace skill created later loads on the next build."""
    storage = tmp_path / "storage"
    config = _base_config(["later"])

    def build() -> SkillsToolkit | None:
        return _build_skills(
            "code",
            config,
            _runtime_paths(storage),
            roots=[tmp_path / "empty"],
        )

    assert _skill_names(build()) == []

    workspace_skills = agent_workspace_root_path(storage, "code") / "skills"
    workspace_skills.mkdir(parents=True)
    _write_skill(workspace_skills, "later", "Later workspace skill")

    assert _skill_names(build()) == ["later"]


def test_skill_listings_use_name_fallback_for_missing_description(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skills missing description should still appear in listings."""
    skill_dir = tmp_path / "alpha"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("---\nname: alpha\n---\n\n# Body\n", encoding="utf-8")
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [tmp_path])

    listings = skills_module.list_skill_listings(())

    assert [(listing.name, listing.description) for listing in listings] == [("alpha", "alpha")]
    listing = skills_module.resolve_skill_listing("alpha", ())
    assert listing is not None
    assert listing.description == "alpha"


def test_skill_listings_include_the_plugins_skills_labeled_plugin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plugin's skill directory is one of the listed roots, and its skills say they come from a plugin."""
    plugin_root = tmp_path / "plugin-skills"
    _write_skill(plugin_root, "plugin-only", "From a plugin")
    monkeypatch.setattr(skills_module, "get_user_skills_dir", lambda: tmp_path / "user")

    listing = skills_module.resolve_skill_listing("plugin-only", (plugin_root,))

    assert listing is not None
    assert (listing.description, listing.origin) == ("From a plugin", "plugin")


@pytest.mark.parametrize(
    ("frontmatter", "description"),
    [
        ("description: Aliased skill\nmetadata:\n  defaults: &d {os: [linux]}\n  openclaw: *d\n", "Aliased skill"),
        # Not YAML: an unquoted value holding ": " is read as ``key: value`` lines.
        ("description: Use when: the build fails\n", "Use when: the build fails"),
    ],
    ids=["yaml-aliases", "not-yaml"],
)
def test_operator_skill_listings_read_frontmatter_like_agent_loading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frontmatter: str,
    description: str,
) -> None:
    """An operator-root skill an agent loads is listed as the agent sees it, though workspace skills would refuse it."""
    skill_dir = tmp_path / "operator"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(f"---\nname: operator\n{frontmatter}---\n", encoding="utf-8")
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [tmp_path])

    loaded = [(skill.name, skill.description) for skill in skills_module._load_root_skills(tmp_path)]
    listed = [(listing.name, listing.description) for listing in skills_module.list_skill_listings(())]

    assert loaded == listed == [("operator", description)]
    assert skills_module.resolve_skill_listing("operator", ()) is not None


def test_operator_skill_frontmatter_that_is_not_yaml_warns_with_its_file_and_line(tmp_path: Path) -> None:
    """The warning for an operator skill read as ``key: value`` lines names its SKILL.md and the line YAML refused."""
    skill_file = tmp_path.resolve() / "operator" / "SKILL.md"
    skill_file.parent.mkdir()
    skill_file.write_text("---\nname: operator\ndescription: Use when: X\n---\n", encoding="utf-8")

    with capture_logs() as logs:
        skills = skills_module._load_root_skills(tmp_path)

    assert [(skill.name, skill.description) for skill in skills] == [("operator", "Use when: X")]
    [warning] = [entry for entry in logs if entry["event"] == "Error parsing skill frontmatter as YAML"]
    assert warning["path"] == str(skill_file)
    assert "line 3, column" in warning["error"]


def test_operator_skill_listings_skip_a_skill_with_a_blank_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skill whose frontmatter name is blank is not listed, and the skills beside it still are."""
    _write_skill(tmp_path, "valid", "Valid skill")
    nameless_dir = tmp_path / "nameless"
    nameless_dir.mkdir()
    (nameless_dir / "SKILL.md").write_text('---\nname: ""\ndescription: No name\n---\n', encoding="utf-8")
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [tmp_path])

    assert [listing.name for listing in skills_module.list_skill_listings(())] == ["valid"]


def test_skill_with_no_frontmatter_uses_name_fallback_across_discovery_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skills without YAML frontmatter should still resolve consistently."""
    skill_dir = tmp_path / "mindroom-dev"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text("# MindRoom Dev\n\nJust markdown, no frontmatter.\n")

    config = _base_config(["mindroom-dev"])
    skills = _build_skills(
        "code",
        config,
        _runtime_paths(tmp_path),
        roots=[tmp_path],
    )
    assert _skill_names(skills) == ["mindroom-dev"]
    skill = _skill(skills, "mindroom-dev")
    assert skill.description == "mindroom-dev"

    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [tmp_path])
    listing = skills_module.resolve_skill_listing("mindroom-dev", ())
    assert listing is not None
    assert listing.description == "mindroom-dev"


def test_skill_with_mindroom_prefix_loads(tmp_path: Path) -> None:
    """Skills with 'mindroom' in the name should load without issues."""
    _write_skill(tmp_path, "mindroom-helper", "MindRoom helper skill")

    config = _base_config(["mindroom-helper"])
    skills = _build_skills(
        "code",
        config,
        _runtime_paths(tmp_path),
        roots=[tmp_path],
    )
    assert _skill_names(skills) == ["mindroom-helper"]


def test_skill_with_empty_scripts_dir_loads(tmp_path: Path) -> None:
    """Skills with an empty scripts/ directory should load fine."""
    _write_skill(tmp_path, "empty-scripts", "Has empty scripts dir")
    (tmp_path / "empty-scripts" / "scripts").mkdir()

    config = _base_config(["empty-scripts"])
    skills = _build_skills(
        "code",
        config,
        _runtime_paths(tmp_path),
        roots=[tmp_path],
    )
    assert _skill_names(skills) == ["empty-scripts"]


@pytest.mark.parametrize("tools_use_workdir", [False, True])
def test_skill_tools_accept_mindroom_output_path(tmp_path: Path, tools_use_workdir: bool) -> None:
    """The shared schema and receipt describe where text and raw binary exports land."""
    skill_path = _write_skill(tmp_path / "global", "demo", "Demo skill")
    (skill_path.parent / "guide.md").write_text("# Guide", encoding="utf-8")
    image = skill_path.parent / "image.png"
    image.write_bytes(b"\x89PNG\x00example")
    (skill_path.parent / "nul-bytes.txt").write_bytes(b"valid UTF-8 with a NUL\x00")
    workspace_root = tmp_path / "workspace"
    workspace_root.mkdir()
    policy = ToolOutputFilePolicy(workspace_root=workspace_root, tools_use_workdir=tools_use_workdir)
    skills = _build_skills(
        "code",
        _base_config(["demo"]),
        _runtime_paths(tmp_path),
        roots=[tmp_path / "global"],
        output_file_policy=policy,
    )
    assert skills is not None
    [tool] = adapt_toolkit(skills).functions
    schema = tool.parameters["properties"]["mindroom_output_path"]
    assert schema == {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        **(
            {
                "description": "Optional path under saved tool outputs dir: save full supported output and return a receipt with its absolute path.",
            }
            if tools_use_workdir
            else {}
        ),
    }
    inline = json.loads(tool.entrypoint("demo"))
    assert inline["content"] == skill_path.read_text()
    assert inline["directory"] == skill_path.parent.as_posix()
    binary = json.loads(tool.entrypoint("demo", "image.png"))
    assert binary["binary"]
    assert binary["mime_type"] == "image/png"
    assert binary["size_bytes"] == len(image.read_bytes())
    assert binary["hint"].startswith("Pass mindroom_output_path")
    assert binary["runnable_path"] == image.as_posix()
    assert json.loads(tool.entrypoint("demo", "nul-bytes.txt"))["binary"]
    output_root = policy.saved_output_dir if tools_use_workdir else workspace_root
    for path, target, output_format in (
        (None, "out/instructions.json", "json"),
        ("guide.md", "out/guide.json", "json"),
        ("image.png", "out/image.png", "binary"),
    ):
        receipt = tool.entrypoint("demo", path, mindroom_output_path=target)["mindroom_tool_output"]
        saved = output_root / target
        assert receipt["status"] == "saved_to_file"
        assert receipt["format"] == output_format
        assert receipt["path"] == (saved.as_posix() if tools_use_workdir else target)
        if output_format == "json":
            assert json.loads(saved.read_text())["content"] == ("# Guide" if path else inline["content"])
        else:
            assert saved.read_bytes() == image.read_bytes()
    overwritten = tool.entrypoint("demo", "image.png", mindroom_output_path="out/image.png")["mindroom_tool_output"]
    assert overwritten["overwritten"] is True
    assert overwritten["bytes"] == image.stat().st_size
    refused = tool.entrypoint("demo", "image.png", mindroom_output_path="../outside.png")
    assert refused["mindroom_tool_output"]["status"] == "error"


@pytest.mark.parametrize("worker_isolated", [False, True], ids=["local", "worker"])
def test_skill_paths_use_execution_placement_not_output_policy(tmp_path: Path, worker_isolated: bool) -> None:
    """Local tools without an alternate workdir still receive paths; workers get only workspace-relative paths."""
    workspace = tmp_path / "workspace"
    workspace_skill = _write_skill(workspace / "skills", "local-guide", "Workspace guide").parent
    operator = _write_skill(tmp_path / "operator", "installed-guide", "Operator guide").parent
    for directory in (workspace_skill, operator):
        (directory / "image.png").write_bytes(b"\xffPNG")
    skills = _build_skills(
        "code",
        _base_config(["installed-guide"]),
        _runtime_paths(tmp_path),
        roots=[operator.parent],
        workspace_root=workspace,
        output_file_policy=ToolOutputFilePolicy(workspace_root=workspace),
        worker_isolated=worker_isolated,
        worker_mounts_workspace=worker_isolated,
    )
    assert skills is not None
    workspace_directory = "skills/local-guide" if worker_isolated else workspace_skill.as_posix()
    assert _call(skills, "skill", "local-guide")["directory"] == workspace_directory
    assert _call(skills, "skill", "local-guide", "image.png")["runnable_path"] == f"{workspace_directory}/image.png"
    operator_payload = _call(skills, "skill", "installed-guide")
    operator_binary = _call(skills, "skill", "installed-guide", "image.png")
    if worker_isolated:
        assert "directory" not in operator_payload
        assert "runnable_path" not in operator_binary
    else:
        assert operator_payload["directory"] == operator.as_posix()
        assert operator_binary["runnable_path"] == (operator / "image.png").as_posix()


def test_bundled_large_support_file_is_auto_saved(tmp_path: Path) -> None:
    """Protect context even though the skill tool owns the explicit output-path argument."""
    skills = _build_skills(
        "code",
        _base_config(["mindroom-docs"]),
        _runtime_paths(tmp_path),
        roots=[skills_module._get_bundled_skills_dir()],
        output_file_policy=ToolOutputFilePolicy(workspace_root=tmp_path),
    )
    assert skills is not None
    [tool] = adapt_toolkit(skills).functions
    path = "references/page__tools__execution-and-coding__index.md"
    receipt = tool.entrypoint("mindroom-docs", path)["mindroom_tool_output"]
    assert receipt["status"] == "saved_to_file"
    assert receipt["auto_saved"]
    saved = json.loads((tmp_path / receipt["path"]).read_text())
    assert saved["path"] == path
    assert saved["content"] == (_skill(skills, "mindroom-docs").source_path / path).read_bytes().decode()


def test_skill_tools_without_policy_do_not_offer_output_paths(tmp_path: Path) -> None:
    """A direct call cannot export bytes when the adapted schema hides the argument."""
    skill_path = _write_skill(tmp_path / "global", "demo", "Demo skill")
    (skill_path.parent / "image.png").write_bytes(b"\xffPNG")
    skills = _build_skills("code", _base_config(["demo"]), _runtime_paths(tmp_path), roots=[tmp_path / "global"])
    assert skills is not None
    [tool] = adapt_toolkit(skills).functions
    assert set(tool.parameters["properties"]) == {"name", "path"}
    assert _call(skills, "skill", "demo")["directory"] == skill_path.parent.as_posix()
    binary = _call(skills, "skill", "demo", "image.png")
    assert binary["runnable_path"] == (skill_path.parent / "image.png").as_posix()
    assert "hint" not in binary
    assert (
        "mindroom_output_path is unavailable"
        in json.loads(skills.skill("demo", mindroom_output_path="out.json"))["error"]
    )


def test_skill_root_loads_are_cached_until_a_skill_file_changes(tmp_path: Path) -> None:
    """A root's skills load once and load again after one of its files is edited."""
    skill_path = _write_skill(tmp_path, "alpha", "Alpha v1")
    try:
        first_load = skills_module._load_root_skills(tmp_path)
        assert first_load[0].description == "Alpha v1"
        assert skills_module._load_root_skills(tmp_path) is first_load

        old_mtime = skill_path.stat().st_mtime_ns
        skill_path = _write_skill(tmp_path, "alpha", "Alpha v2")
        os.utime(skill_path, ns=(old_mtime + 2_000_000_000, old_mtime + 2_000_000_000))

        refreshed = skills_module._load_root_skills(tmp_path)
        assert refreshed is not first_load
        assert refreshed[0].description == "Alpha v2"
    finally:
        skills_module.clear_skill_cache()


def test_operator_support_files_refresh_only_when_read(tmp_path: Path) -> None:
    """Support files change neither the watcher snapshot nor prompt, and are read from disk on demand."""
    skill_dir = _write_skill(tmp_path, "alpha", "Alpha").parent
    snapshot = skills_module.get_skill_snapshot([tmp_path])
    skills = _build_skills("code", _base_config(["alpha"]), _runtime_paths(tmp_path), roots=[tmp_path])
    assert skills is not None
    block = skills.prompt_block()
    assert _call(skills, "skill", "alpha")["files"] == []
    _write_skill_script(skill_dir, "check.sh", "echo ok\n")
    assert skills_module.get_skill_snapshot([tmp_path]) == snapshot
    assert skills.prompt_block() == block
    assert _call(skills, "skill", "alpha")["files"] == ["scripts/check.sh"]
    assert _call(skills, "skill", "alpha", "scripts/check.sh")["content"] == "echo ok\n"
    (skill_dir / "scripts/check.sh").unlink()
    assert _call(skills, "skill", "alpha")["files"] == []


def test_a_skill_folder_linked_into_an_operator_root_is_listed_offered_and_refreshed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A skill folder symlinked into a root after a first load shows, and its edits and its removal show too."""
    root = tmp_path / "skills"
    _write_skill(root, "alpha", "Alpha")
    linked_file = _write_skill(tmp_path / "elsewhere", "beta", "Beta v1")
    config = _base_config(["alpha", "beta"])
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [root])

    def listed() -> list[tuple[str, str]]:
        return [(listing.name, listing.description) for listing in skills_module.list_skill_listings(())]

    def offered() -> SkillsToolkit | None:
        return _build_skills("code", config, _runtime_paths(tmp_path), roots=[root])

    try:
        assert listed() == [("alpha", "Alpha")]
        assert _skill_names(offered()) == ["alpha"]

        (root / "beta").symlink_to(linked_file.parent, target_is_directory=True)
        assert listed() == [("alpha", "Alpha"), ("beta", "Beta v1")]
        assert _skill_names(offered()) == ["alpha", "beta"]

        old_mtime = linked_file.stat().st_mtime_ns
        _write_skill(tmp_path / "elsewhere", "beta", "Beta v2")
        os.utime(linked_file, ns=(old_mtime + 2_000_000_000, old_mtime + 2_000_000_000))
        assert listed() == [("alpha", "Alpha"), ("beta", "Beta v2")]
        skills = offered()
        assert skills is not None
        assert _skill(skills, "beta").description == "Beta v2"

        (root / "beta").unlink()
        assert listed() == [("alpha", "Alpha")]
        assert _skill_names(offered()) == ["alpha"]
    finally:
        skills_module.clear_skill_cache()


def test_repointed_operator_skill_refreshes_even_with_the_same_mtime_and_size(tmp_path: Path) -> None:
    """A linked package update can preserve timestamps and sizes without keeping the same instructions."""
    root = tmp_path / "skills"
    root.mkdir()
    original = _write_skill(tmp_path / "old", "alpha", "Alpha v1")
    updated = _write_skill(tmp_path / "new", "alpha", "Alpha v2")
    old_stat = original.stat()
    os.utime(updated, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
    assert updated.stat().st_size == old_stat.st_size
    assert updated.stat().st_mtime_ns == old_stat.st_mtime_ns
    link = root / "alpha"
    link.symlink_to(original.parent, target_is_directory=True)
    snapshot = skills_module.get_skill_snapshot([root])
    config = _base_config(["alpha"])
    before = _build_skills("code", config, _runtime_paths(tmp_path), roots=[root])
    assert before is not None
    assert _call(before, "skill", "alpha")["description"] == "Alpha v1"

    replacement = root / ".replacement"
    replacement.symlink_to(updated.parent, target_is_directory=True)
    replacement.replace(link)

    after = _build_skills("code", config, _runtime_paths(tmp_path), roots=[root])
    assert after is not None
    assert _call(after, "skill", "alpha")["description"] == "Alpha v2"
    assert skills_module.get_skill_snapshot([root]) != snapshot


@pytest.mark.parametrize("operation", ["traverse", "resolve"])
def test_inaccessible_operator_root_does_not_break_discovery_or_the_watcher(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """Failures even before reading the root contents must not suppress other roots."""
    root = tmp_path.resolve()
    unreadable, readable = root / "unreadable", root / "readable"
    _write_skill(unreadable, "beta", "Beta")
    alpha = _write_skill(readable, "alpha", "Alpha")
    path_type = type(tmp_path)
    stat = path_type.stat
    resolve = path_type.resolve

    def mask_stat(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        if path == unreadable or unreadable in path.parents:
            raise PermissionError(path)
        return stat(path, follow_symlinks=follow_symlinks)

    def mask_resolve(path: Path, *, strict: bool = False) -> Path:
        if path == unreadable:
            raise PermissionError(path)
        return resolve(path, strict=strict)

    if operation == "traverse":
        monkeypatch.setattr(path_type, "stat", mask_stat)
    else:
        monkeypatch.setattr(path_type, "resolve", mask_resolve)

    workspace = agent_workspace_root_path(tmp_path / "storage", "code")
    roots = [unreadable, readable]
    with capture_logs() as logs:
        toolkit = build_skills_toolkit(
            "code",
            _base_config(["alpha", "beta"]),
            workspace_root=workspace,
            plugin_skill_roots=roots,
        )
        listings = skills_module.list_skill_listings(roots)
        snapshot = skills_module.get_skill_snapshot(roots)

    assert _skill_names(toolkit) == ["alpha"]
    assert [listing.path for listing in listings if listing.origin == "plugin"] == [alpha]
    assert [entry[0] for entry in snapshot] == [str(alpha.resolve())]
    assert any(row["log_level"] == "warning" and row.get("path") == str(unreadable) for row in logs)


def test_an_operator_root_that_cannot_be_listed_hides_only_its_own_skills(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A root whose directory cannot be listed loads nothing, while the other roots still load and list."""
    unreadable = (tmp_path / "unreadable").resolve()
    readable = tmp_path / "readable"
    _write_skill(unreadable, "beta", "Beta")
    _write_skill(readable, "alpha", "Alpha")
    skill_folders = skills_module._skill_folders

    def refuse_unreadable(root: Path) -> list[Path]:
        if root == unreadable:
            raise PermissionError(root)
        return skill_folders(root)

    monkeypatch.setattr(skills_module, "_skill_folders", refuse_unreadable)
    monkeypatch.setattr(skills_module, "default_skill_roots", lambda _plugin_skill_roots: [unreadable, readable])

    assert [listing.name for listing in skills_module.list_skill_listings(())] == ["alpha"]
    config = _base_config(["alpha", "beta"])
    assert _skill_names(_build_skills("code", config, _runtime_paths(tmp_path), roots=[unreadable, readable])) == [
        "alpha",
    ]


def test_workspace_skills_above_the_count_cap_are_skipped_with_a_warning(tmp_path: Path) -> None:
    """A workspace with more skills than the cap loads the first ones and says so instead of silently dropping."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    for index in range(skills_module._MAX_WORKSPACE_SKILLS + 1):
        _write_skill(workspace_skills, f"skill-{index:04d}", "Numbered skill")

    with capture_logs() as logs:
        skills = _load_workspace_only(tmp_path, storage)

    assert len(_skill_names(skills)) == skills_module._MAX_WORKSPACE_SKILLS
    assert any(
        entry["log_level"] == "warning" and entry.get("limit") == skills_module._MAX_WORKSPACE_SKILLS for entry in logs
    )


def test_workspace_skills_stay_within_a_file_cap_and_a_total_budget(tmp_path: Path) -> None:
    """One oversized SKILL.md is refused, and skills beyond the total budget are skipped, each with a warning."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    _write_skill(workspace_skills, "huge", "Too big")
    (workspace_skills / "huge" / "SKILL.md").write_text(
        "---\nname: huge\ndescription: big\n---\n" + "x" * (2 << 20),
        encoding="utf-8",
    )
    for index in range(10):
        _write_skill(workspace_skills, f"skill-{index}", "Large skill")
        with (workspace_skills / f"skill-{index}" / "SKILL.md").open("a", encoding="utf-8") as skill_file:
            skill_file.write("x" * (900 << 10))

    with capture_logs() as logs:
        skills = _load_workspace_only(tmp_path, storage)

    names = _skill_names(skills)
    assert "huge" not in names
    assert 0 < len(names) < 10
    warnings = [entry for entry in logs if entry["log_level"] == "warning"]
    assert any(str(entry.get("path", "")).endswith("huge/SKILL.md") for entry in warnings)
    assert any("budget" in entry["event"] for entry in warnings)


def test_workspace_skills_that_fail_to_load_still_spend_the_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each SKILL.md is charged before it is parsed, so planted files cannot make one build parse without bound."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    for index in range(20):
        broken = workspace_skills / f"broken-{index:02d}"
        broken.mkdir()
        (broken / "SKILL.md").write_text("---\n- not a mapping\n---\n" + "x" * (900 << 10), encoding="utf-8")
    _write_skill(workspace_skills, "valid", "Sorted after every broken skill")
    parse = skills_module.parse_skill_markdown
    parse_count = 0

    def recording_parse(content: str) -> tuple[dict[str, Any], str]:
        nonlocal parse_count
        parse_count += 1
        return parse(content)

    monkeypatch.setattr(skills_module, "parse_skill_markdown", recording_parse)

    with capture_logs() as logs:
        skills = _load_workspace_only(tmp_path, storage)

    assert _skill_names(skills) == []
    assert 0 < parse_count < 10
    assert any("budget" in entry["event"] for entry in logs if entry["log_level"] == "warning")


def test_workspace_skill_descriptions_count_toward_the_budget_and_are_capped(tmp_path: Path) -> None:
    """Descriptions reach every system prompt, so they are capped and counted with the rest of each skill."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    for index in range(20):
        _write_skill(workspace_skills, f"skill-{index:02d}", "d" * (900 << 10))

    with capture_logs() as logs:
        skills = _load_workspace_only(tmp_path, storage)

    assert skills is not None
    assert len(skills.prompt_block()) < 1 << 20
    assert any("description" in entry["event"] for entry in logs if entry["log_level"] == "warning")


def test_workspace_skill_frontmatter_with_yaml_aliases_is_refused(tmp_path: Path) -> None:
    """A few lines of aliases describe a tree far larger than the file, so such frontmatter is refused."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    _write_skill(workspace_skills, "plain", "Plain skill")
    aliased_dir = workspace_skills / "aliased"
    aliased_dir.mkdir()
    (aliased_dir / "SKILL.md").write_text(
        "---\nname: aliased\ndescription: Aliased skill\nmetadata:\n"
        f"  a: &a [{', '.join(['x'] * 100)}]\n"
        f"  b: &b [{', '.join(['*a'] * 100)}]\n"
        f"  c: [{', '.join(['*b'] * 100)}]\n"
        "---\nbody\n",
        encoding="utf-8",
    )

    with capture_logs() as logs:
        skills = _load_workspace_only(tmp_path, storage)

    assert _skill_names(skills) == ["plain"]
    assert any("aliases" in str(entry.get("error", "")) for entry in logs if entry["log_level"] == "warning")


def test_workspace_skill_frontmatter_nested_too_deep_is_refused(tmp_path: Path) -> None:
    """The C composer recurses once per nesting level, so deep frontmatter is refused before it overflows the stack."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    _write_skill(workspace_skills, "plain", "Plain skill")
    nested_dir = workspace_skills / "nested"
    nested_dir.mkdir()
    (nested_dir / "SKILL.md").write_text(
        f"---\nname: nested\ndescription: Nested skill\nmetadata: {'[' * 100_000}{']' * 100_000}\n---\nbody\n",
        encoding="utf-8",
    )

    with capture_logs() as logs:
        skills = _load_workspace_only(tmp_path, storage)

    assert _skill_names(skills) == ["plain"]
    assert any("nest" in str(entry.get("error", "")) for entry in logs if entry["log_level"] == "warning")


@pytest.mark.parametrize(
    ("frontmatter", "reason"),
    [
        ("name: xl_check\ndescription: Use when: the task needs an xlsx check", "line 3, column 22"),
        (f"name: {'x' * 65}\ndescription: Check a workbook", "64 characters"),
    ],
)
def test_refused_workspace_skills_are_reported_with_why(tmp_path: Path, frontmatter: str, reason: str) -> None:
    """A SKILL.md that does not load is reported by its workspace path and reason, while its quoted twin loads."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    (workspace_skills / "xl_check").mkdir()
    (workspace_skills / "xl_check" / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n\n# Body\n", encoding="utf-8")
    (workspace_skills / "xl_quoted").mkdir()
    (workspace_skills / "xl_quoted" / "SKILL.md").write_text(
        '---\nname: xl_quoted\ndescription: "Use when: the task needs an xlsx check"\n---\n\n# Body\n',
        encoding="utf-8",
    )
    refused: list[RefusedWorkspaceSkill] = []

    skills = _build_skills(
        "code",
        _base_config([]),
        _runtime_paths(storage),
        roots=[tmp_path / "global"],
        refused=refused,
    )

    assert _skill_names(skills) == ["xl_quoted"]
    assert [skill.path for skill in refused] == ["skills/xl_check/SKILL.md"]
    assert reason in refused[0].reason
    assert "\n" not in refused[0].reason


def test_workspace_root_markdown_is_refused_without_hiding_child_skills(tmp_path: Path) -> None:
    """Tell the agent how to move the root file without suppressing valid child skills."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    (workspace_skills / "SKILL.md").write_text("---\n- not a mapping\n---\n\n# Body\n", encoding="utf-8")
    _write_skill(workspace_skills, "child", "Child skill")
    refused: list[RefusedWorkspaceSkill] = []

    skills = _build_skills(
        "code",
        _base_config([]),
        _runtime_paths(storage),
        roots=[tmp_path / "global"],
        refused=refused,
    )

    assert _skill_names(skills) == ["child"]
    assert [(skill.path, skill.reason) for skill in refused] == [
        ("skills/SKILL.md", "Place workspace skills in skills/<name>/SKILL.md"),
    ]


def test_refusal_reasons_cannot_bloat_the_prompt(tmp_path: Path) -> None:
    """A parse error that quotes planted frontmatter is cut to a description's length before it reaches a prompt."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    (workspace_skills / "tagged").mkdir()
    (workspace_skills / "tagged" / "SKILL.md").write_text(
        f"---\nname: tagged\ndescription: !<tag:example.com,2026:{'t' * 100_000}> planted\n---\n\n# Body\n",
        encoding="utf-8",
    )
    refused: list[RefusedWorkspaceSkill] = []

    _build_skills(
        "code",
        _base_config([]),
        _runtime_paths(storage),
        roots=[tmp_path / "global"],
        refused=refused,
    )

    assert [skill.path for skill in refused] == ["skills/tagged/SKILL.md"]
    assert "constructor" in refused[0].reason
    assert len(refused[0].reason) <= skills_module.MAX_WORKSPACE_SKILL_DESCRIPTION_CHARS


_NEW_SKILL = "---\nname: many-files\ndescription: Use when testing bounded scans\n---\nBody\n"


def _plant_entries(directory: Path) -> None:
    """Fill a workspace directory the way worker code could, with twice the entries a scan may examine."""
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(2048):
        (directory / f"planted-{index:04d}").touch()


def _count_directory_scans(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record how many entries each descriptor-relative ``os.scandir`` or ``os.listdir`` consumes from now on."""
    scanned: list[int] = []
    real_scandir = os.scandir
    real_listdir = os.listdir

    class CountingEntries:
        def __init__(self, directory_fd: int) -> None:
            self.entries = real_scandir(directory_fd)
            self.index = len(scanned)
            scanned.append(0)

        def __enter__(self) -> CountingEntries:
            return self

        def __exit__(self, *exc_info: object) -> None:
            self.entries.close()

        def __iter__(self) -> CountingEntries:
            return self

        def __next__(self) -> os.DirEntry[str]:
            entry = next(self.entries)
            scanned[self.index] += 1
            return entry

    def counting_scandir(path: int | str = ".") -> object:
        return CountingEntries(path) if isinstance(path, int) else real_scandir(path)

    def counting_listdir(path: int | str = ".") -> list[str]:
        names = real_listdir(path)
        if isinstance(path, int):
            scanned.append(len(names))
        return names

    monkeypatch.setattr(os, "scandir", counting_scandir)
    monkeypatch.setattr(os, "listdir", counting_listdir)
    return scanned


@pytest.mark.parametrize("planted", ["skills", "scripts"])
def test_workspace_skill_listings_stop_scanning_planted_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    planted: str,
) -> None:
    """Every agent build examines a bounded number of workspace entries however many worker code planted."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    if planted == "skills":
        _plant_entries(workspace_skills)
    else:
        _plant_entries(_write_skill(workspace_skills, "many-scripts", "Scripted skill").parent / "scripts")
    scanned = _count_directory_scans(monkeypatch)

    _load_workspace_only(tmp_path, storage)

    assert scanned == [1024 if planted == "skills" else 1]


@pytest.mark.parametrize("change", ["creation", "edit", "archival"])
def test_skill_learning_stops_scanning_planted_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """Skill creation, edits, and archival examine a bounded number of workspace entries however many were planted."""
    _storage, workspace_skills = _workspace_skills(tmp_path)
    notes = "references/notes.md"
    if change == "edit":
        library.create_skill(workspace_skills, "many-files", _NEW_SKILL, reserved_names=frozenset(), learner=False)
        library.write_skill_file(workspace_skills, "many-files", notes, "Notes.", expected_digest=None, learner=False)
        _plant_entries(workspace_skills / "many-files")
        _plant_entries(workspace_skills / ".history" / "many-files")
    else:
        _plant_entries(workspace_skills)
    scanned = _count_directory_scans(monkeypatch)

    if change == "creation":
        library.create_skill(workspace_skills, "many-files", _NEW_SKILL, reserved_names=frozenset(), learner=False)
    elif change == "edit":
        current = library.read_skill_file(workspace_skills, "many-files", notes)
        assert current is not None
        library.write_skill_file(
            workspace_skills,
            "many-files",
            notes,
            "Newer notes.",
            expected_digest=current.digest,
            learner=False,
        )
    else:
        library.archive_unused_skills(workspace_skills, archive_after_days=30, now=datetime.now(UTC))

    assert scanned
    assert max(scanned) <= 1024


@pytest.mark.asyncio
async def test_workspace_skill_loads_on_the_event_loop_record_usage_in_a_thread(tmp_path: Path) -> None:
    """Agno calls skill tools on the event loop, so the usage write, which syncs files, must not block it."""
    storage, workspace_skills = _workspace_skills(tmp_path)
    _write_skill(workspace_skills, "local", "Workspace skill")
    skills = _load_workspace_only(tmp_path, storage)
    assert skills is not None
    writers: list[threading.Thread] = []
    record = record_skill_use

    def spy(skill_path: Path) -> None:
        writers.append(threading.current_thread())
        record(skill_path)

    with patch.object(skills_module, "record_skill_use", spy):
        _call(skills, "skill", "local")
        assert await wait_for_background_tasks(SETTLE_TIMEOUT_SECONDS)
    assert writers
    assert threading.main_thread() not in writers
    assert "last_used_at" in json.loads((workspace_skills / ".usage.json").read_text(encoding="utf-8"))["local"]


@pytest.mark.parametrize(
    ("yaml_preamble", "description"),
    [("description: Check it\r\n", "Check it"), ("", "bare"), ("# Handwritten skill\r\n", "bare")],
    ids=["missing-name", "empty", "comment-only"],
)
def test_workspace_discovery_fills_missing_frontmatter_fields(
    tmp_path: Path,
    yaml_preamble: str,
    description: str,
) -> None:
    """Handwritten skills need not use the stricter format required by skill_manage."""
    storage, root = _workspace_skills(tmp_path)
    raw = f"---\r\n{yaml_preamble}---\r\n# Body\r\n"
    child = root / "bare"
    child.mkdir()
    (child / "SKILL.md").write_bytes(raw.encode())
    skills = _load_workspace_only(tmp_path, storage)
    assert skills is not None
    for path in ((), ("",), ("SKILL.md",), ("./SKILL.md",)):
        payload = _call(skills, "skill", "bare", *path)
        assert payload["skill_name"] == "bare"
        assert payload["content"] == raw
        assert payload["description"] == description


def test_lazy_listing_bounds_do_not_authorize_reads(tmp_path: Path) -> None:
    """A file can still be read by path when omitted due to the listing count or depth limit."""
    storage, root = _workspace_skills(tmp_path)
    skill_dir = _write_skill(root, "local", "Workspace skill").parent
    for index in range(275):
        (skill_dir / f"note-{index:04d}.md").write_text("Note.")
    skills = _load_workspace_only(tmp_path, storage)
    assert skills is not None
    payload = _call(skills, "skill", "local")
    assert payload["files_truncated"] is True
    listed = payload["files"]
    assert len(listed) == 256
    assert listed == sorted(listed)
    omitted = next(path.name for path in skill_dir.glob("note-*.md") if path.name not in listed)
    assert _call(skills, "skill", "local", omitted)["content"] == "Note."
    deep = _write_skill(root, "deep", "Deep skill").parent
    deep_path = "/".join(["nested"] * 8 + ["note.md"])
    (deep / deep_path).parent.mkdir(parents=True)
    (deep / deep_path).write_text("Deep.")
    skills = _load_workspace_only(tmp_path, storage)
    assert skills is not None
    assert _call(skills, "skill", "deep")["files"] == []
    assert _call(skills, "skill", "deep")["files_truncated"] is True
    assert _call(skills, "skill", "deep", deep_path)["content"] == "Deep."


def test_shared_listing_scans_at_most_1024_entries_in_the_whole_tree(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hidden entries count against the scan budget even when no files qualify for listing."""
    storage, root = _workspace_skills(tmp_path)
    skill_dir = _write_skill(root, "local", "Workspace skill").parent
    for index in range(6):
        parent = skill_dir / f"dir-{index}"
        parent.mkdir()
        for entry in range(200):
            (parent / f".hidden-{entry}").touch()
    skills = _load_workspace_only(tmp_path, storage)
    assert skills is not None
    scanned = _count_directory_scans(monkeypatch)
    payload = _call(skills, "skill", "local")
    assert payload["files"] == []
    assert payload["files_truncated"] is True
    assert sum(scanned) == 1024
    scanned.clear()
    assert library.support_file_paths(root, "local") == ((), True)
    assert sum(scanned) == 1024

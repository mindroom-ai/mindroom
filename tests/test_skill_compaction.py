"""Operator compaction reads scoped evidence and replaces only validated learner-owned skills."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from mindroom.cli.main import app
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.providers import registry
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.skill_learning.compact import CompactedSkill, compact_skills
from mindroom.tool_system.worker_routing import ToolExecutionIdentity
from tests.conftest import install_model_providers
from tests.fakes.scripted_model import Await, ScriptedModel, answer

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths


@dataclass(frozen=True)
class _Library:
    config: Config
    paths: RuntimePaths
    root: Path


def _markdown(
    name: str = "deploy-checks",
    body: str = "Use the staged rollout marker.",
    *,
    flags: str = "learned: true",
) -> str:
    return (
        f"---\nname: {name}\ndescription: When verifying a rollout.\nmetadata: {{mindroom: {{{flags}}}}}\n---\n{body}\n"
    )


@pytest.fixture
def library(tmp_path: Path) -> _Library:
    """Use independent config and disk roots with no configured credentials."""
    config = Config(
        agents={"helper": AgentConfig(display_name="Helper", context_files=["AGENTS.md"])},
        models={"default": ModelConfig(provider="openai", id="test-model")},
    )
    paths = resolve_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "state", process_env={})
    return _Library(config, paths, paths.storage_root / "agents" / "helper" / "workspace" / "skills")


def _skill(root: Path, *, directory: str = "deploy-checks", markdown: str | None = None) -> Path:
    skill = root / directory
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(markdown if markdown is not None else _markdown(body="Generic advice.\n" * 950))
    return skill


def _snapshot(root: Path) -> dict[str, bytes | str | None]:
    return {
        path.relative_to(root).as_posix(): path.readlink().as_posix()
        if path.is_symlink()
        else (None if path.is_dir() else path.read_bytes())
        for path in root.rglob("*")
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    plan: CompactedSkill | None = None,
    *,
    alias: str = "default",
) -> ScriptedModel:
    plan = plan or CompactedSkill(skill_md=_markdown(), summary="Kept the rollout marker.")
    model = ScriptedModel([answer(plan.model_dump_json(), chunk=4096)])
    install_model_providers(monkeypatch, {alias: model})
    return model


@pytest.mark.asyncio
async def test_preview_uses_support_contents_and_standing_context(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send real support text and standing context, but leave the workspace untouched."""
    skill = _skill(library.root)
    (skill / "references").mkdir()
    (skill / "references" / "rollout.md").write_text("The rollout marker only works after the second checkpoint.")
    (skill / "scripts").mkdir()
    (skill / "scripts" / "rollout.sh").write_text("# Read the staged marker before verifying.")
    (library.root.parent / "AGENTS.md").write_text("Always check the deployment region before using the marker.")
    (library.root.parent / "MEMORY.md").write_text("Never verify a rollout during the weekly window.")
    (library.root.parent / "knowledge").mkdir()
    (library.root.parent / "knowledge" / "unmanaged").symlink_to(skill, target_is_directory=True)
    before = _snapshot(library.root.parent)
    library.config.models["editor"] = ModelConfig(provider="openai", id="editor-test")
    library.config.agents["helper"].skill_learning.model = "editor"
    model = _install(monkeypatch, alias="editor")

    [result] = await compact_skills(library.config, library.paths, "helper")

    assert result.status == "dry_run"
    assert result.name == result.directory == "deploy-checks"
    assert result.before is not None
    assert result.before.markdown_chars > 12_000
    assert result.before.total_bytes > result.before.markdown_chars
    assert result.before.support_files == 2
    assert result.after is not None
    assert result.after.markdown_chars == len(_markdown())
    assert result.after.total_bytes == len(_markdown().encode())
    assert result.after.support_files == 0
    assert result.summary == "Kept the rollout marker."
    assert "+Use the staged rollout marker." in result.diff
    assert result.backup_path is None
    assert _snapshot(library.root.parent) == before
    [request] = model.requests
    assert request.output_schema is CompactedSkill
    assert not request.overrides.wait_for_connectivity
    prompt = request.messages[-1].get_content_string()
    for evidence in (
        "Generic advice.",
        "The rollout marker only works after the second checkpoint.",
        "Read the staged marker before verifying.",
        "Standing context index:",
        "Always check the deployment region",
        "Never verify a rollout during the weekly window.",
    ):
        assert evidence in prompt


@pytest.mark.asyncio
async def test_apply_backs_up_tree_before_replacement(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot the real tree, replace files atomically, and retain activity records."""
    # Usage alone also makes a skill eligible, even after a human has rewritten its frontmatter.
    skill = _skill(library.root, markdown=_markdown(body="Generic advice.\n" * 950, flags=""))
    (skill / "references" / "nested").mkdir(parents=True)
    (skill / "references" / "nested" / "old.md").write_text("An obsolete reference.")
    (skill / "empty").mkdir()
    (skill / "binary.dat").write_bytes(b"\x00\xff")
    (skill / ".note").write_text("Local note.")
    outside = library.root.parent / "outside.txt"
    outside.write_text("Do not copy this file.")
    (skill / "linked.md").symlink_to(outside)
    usage = library.root / ".usage.json"
    usage.write_text(
        json.dumps(
            {
                "deploy-checks": {
                    "created_by": "learner",
                    "created_at": "2026-01-01T00:00:00Z",
                    "last_used_at": "2026-02-01T00:00:00Z",
                },
            },
        ),
    )
    original, original_usage = _snapshot(skill), usage.read_bytes()
    plan = CompactedSkill(skill_md=_markdown(), support_files={"guides/marker.md": "Staged marker format: YAML."})
    model = _install(monkeypatch, plan)

    # An already-open file should still refer to the old inode, not an in-place rewrite.
    with (skill / "SKILL.md").open("rb") as old_markdown:
        [result] = await compact_skills(library.config, library.paths, "helper", apply=True)
        assert old_markdown.read() == original["SKILL.md"]

    assert result.status == "applied"
    assert result.backup_path is not None
    assert result.backup_path.parent.parent == library.root / ".backups"
    assert result.backup_path.parent.name.endswith("Z")
    assert result.backup_path.name == skill.name
    assert _snapshot(result.backup_path) == {path: data for path, data in original.items() if path != "linked.md"}
    assert _snapshot(skill) == {
        "SKILL.md": plan.skill_md.encode(),
        "guides": None,
        "guides/marker.md": plan.support_files["guides/marker.md"].encode(),
        ".note": b"Local note.",
        "linked.md": outside.as_posix(),
    }
    assert usage.read_bytes() == original_usage
    assert outside.read_text() == "Do not copy this file."
    prompt = model.requests[0].messages[-1].get_content_string()
    assert "Do not copy this file." not in prompt
    assert "[Non-text file omitted.]" in prompt
    # A later scan does not discover the backups as skills.
    [skipped] = await compact_skills(library.config, library.paths, "helper")
    assert skipped.status == "skipped"


@pytest.mark.asyncio
async def test_force_only_selects_learner_owned_and_reports_unmatched(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep pins and human ownership authoritative even when forcing compaction."""
    _skill(library.root, directory="adopted-folder", markdown=_markdown())
    _skill(library.root, directory="pinned", markdown=_markdown("pinned", flags="learned: true, pinned: true"))
    _skill(library.root, directory="human", markdown=_markdown("human", flags=""))
    provider = _install(monkeypatch)

    results = await compact_skills(library.config, library.paths, "helper")
    assert {result.status for result in results} == {"skipped"}
    assert not provider.requests

    results = await compact_skills(
        library.config,
        library.paths,
        "helper",
        skill_names=["deploy-checks", "pinned", "human", "absent"],
        force=True,
    )
    by_name = {result.name: result for result in results}
    assert by_name["deploy-checks"].status == "dry_run"
    assert by_name["deploy-checks"].directory == "adopted-folder"
    assert by_name["pinned"].summary == "Pinned."
    assert by_name["human"].summary == "Not learner-owned."
    assert all(by_name[name].status == "skipped" for name in ("pinned", "human"))
    assert by_name["absent"].status == "error"
    assert by_name["absent"].error == "No matching workspace skill."
    assert len(provider.requests) == 1


@pytest.mark.parametrize("trigger", ["bytes", "count"])
@pytest.mark.asyncio
async def test_support_bloat_is_sufficient(library: _Library, monkeypatch: pytest.MonkeyPatch, trigger: str) -> None:
    """Consider the bytes and count of support files independently of SKILL.md length."""
    skill = _skill(library.root, markdown=_markdown())
    if trigger == "bytes":
        (skill / "details.txt").write_text("repeated text\n" * 10_000)
    else:
        for number in range(7):
            (skill / f"note-{number}.txt").write_text("One rule.")
    model = _install(monkeypatch)

    [result] = await compact_skills(library.config, library.paths, "helper")

    assert result.status == "dry_run"
    prompt = model.requests[0].messages[-1].get_content_string()
    assert len(prompt) < 64_100
    if trigger == "bytes":
        assert "[File truncated: evidence limit.]" in prompt


@pytest.mark.parametrize(
    ("plan", "refusal"),
    [
        (CompactedSkill(skill_md=_markdown(body="a" * 12_001)), "character cap"),
        (CompactedSkill(skill_md=_markdown(), support_files={"text.txt": "🪴" * 16_000}), "byte cap"),
        (CompactedSkill(skill_md=_markdown(), support_files={f"{i}.txt": "text" for i in range(7)}), "count cap"),
        (CompactedSkill(skill_md=_markdown(), support_files={"text.txt": "a" * 16_001}), "oversized support"),
        (
            CompactedSkill(skill_md=_markdown(), support_files={"text.txt": "-----BEGIN PRIVATE KEY-----"}),
            "literal credential",
        ),
        (CompactedSkill(skill_md=_markdown("wrong-name")), "name must be exactly"),
        (CompactedSkill(skill_md=_markdown(flags="")), "learned: true"),
        (CompactedSkill(skill_md=_markdown(flags="learned: true, pinned: true")), "learned: true"),
        (CompactedSkill(skill_md=_markdown(), support_files={"../outside.txt": "wrong"}), "safe POSIX"),
        (CompactedSkill(skill_md=_markdown(), support_files={"SKILL.md": "wrong"}), "reserved"),
        (
            CompactedSkill(skill_md=_markdown(), support_files={"notes": "file", "notes/checks.md": "nested"}),
            "conflicts",
        ),
        (CompactedSkill(skill_md=_markdown(), support_files={"linked/notes.md": "wrong"}), "protected entry"),
    ],
)
@pytest.mark.asyncio
async def test_invalid_output_never_writes(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    plan: CompactedSkill,
    refusal: str,
) -> None:
    """Refuse malformed, oversized, or unsafe proposals before touching disk."""
    skill = _skill(library.root)
    outside = library.root.parent / "outside"
    outside.mkdir()
    (skill / "linked").symlink_to(outside, target_is_directory=True)
    before = _snapshot(library.root.parent)
    _install(monkeypatch, plan)

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert refusal in result.error
    assert _snapshot(library.root.parent) == before


@pytest.mark.asyncio
async def test_apply_refuses_a_changed_tree(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never overwrite a support file changed while the model was running."""
    skill = _skill(library.root)
    original = (skill / "SKILL.md").read_bytes()
    reference = skill / "details.txt"
    reference.write_text("Original rule.")

    async def edit_reference() -> None:
        reference.write_text("Someone else just edited this rule.")

    out = CompactedSkill(skill_md=_markdown())
    model = ScriptedModel([[Await(edit_reference), *answer(out.model_dump_json())]])
    install_model_providers(monkeypatch, {"default": model})

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert "changed" in result.error
    assert (skill / "SKILL.md").read_bytes() == original
    assert reference.read_text() == "Someone else just edited this rule."
    assert not (library.root / ".backups").exists()


@pytest.mark.asyncio
async def test_refuses_to_apply_without_a_complete_backup(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """A symlink at the backup location cannot redirect or permit an unbacked write."""
    _skill(library.root)
    outside = library.root.parent / "elsewhere"
    outside.mkdir()
    (library.root / ".backups").symlink_to(outside, target_is_directory=True)
    before = _snapshot(library.root.parent)
    _install(monkeypatch)

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.backup_path is None
    assert _snapshot(library.root.parent) == before


@pytest.mark.parametrize("scope", ["memory-purpose", "agent"])
@pytest.mark.asyncio
async def test_policy_blocks_model_before_building_adapter(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
) -> None:
    """Apply both policy ceilings before a private workspace could reach the model."""
    library.config.agents["helper"].private = AgentPrivateConfig(per="user")
    if scope == "agent":
        library.config.agents["helper"].allow_ai_tags = ["local"]
    else:
        library.config.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
    identity = ToolExecutionIdentity("matrix", "helper", "@requester:example.org", None, None, None, None)
    workspace = resolve_agent_runtime("helper", library.config, library.paths, identity).workspace.root
    _skill(workspace / "skills")
    build_adapter = Mock(side_effect=AssertionError("Attempted to build a disallowed model adapter."))
    monkeypatch.setattr(registry, "_build_adapter", build_adapter)

    [result] = await compact_skills(library.config, library.paths, "helper", identity=identity, apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert "blocked for memory" in result.error
    assert not (workspace / "skills" / ".backups").exists()
    build_adapter.assert_not_called()


def test_compact_cli(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real command in preview and write modes against a temporary config."""
    library.paths.config_path.write_text(
        "agents:\n  helper:\n    display_name: Helper\nmodels:\n  default:\n    provider: openai\n    id: test-model\n",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(library.paths.storage_root))
    skill = _skill(library.root)
    original = (skill / "SKILL.md").read_bytes()
    runner = CliRunner()
    command = ["skills", "compact"]
    config = ["--config", str(library.paths.config_path)]

    help_result = runner.invoke(app, [*command, "--help"])
    assert help_result.exit_code == 0
    assert all(
        flag in help_result.output for flag in ("--agent", "--skill", "--dry-run", "--apply", "--requester", "--diff")
    )
    assert runner.invoke(app, [*command, *config]).exit_code == 2
    unknown = runner.invoke(app, [*command, *config, "--agent", "unknown"])
    assert unknown.exit_code == 1
    assert "Unknown agent 'unknown'" in unknown.output
    options = [*command, *config, "--agent", "helper", "-s", "deploy-checks"]
    unknown_model = runner.invoke(app, [*options, "--model", "unknown"])
    assert unknown_model.exit_code == 1
    assert "Unknown model alias 'unknown'" in unknown_model.output

    _install(monkeypatch)
    preview = runner.invoke(app, [*options, "--diff"])
    assert preview.exit_code == 0, preview.output
    assert "dry_run" in preview.output
    assert "bytes" in preview.output
    assert "support files" in preview.output
    assert "+Use the staged rollout marker." in preview.output
    assert (skill / "SKILL.md").read_bytes() == original
    assert not (library.root / ".backups").exists()

    _install(monkeypatch)
    applied = runner.invoke(app, [*options, "--apply"])
    assert applied.exit_code == 0, applied.output
    assert "applied" in applied.output
    assert "Backup:" in applied.output
    assert "+++" not in applied.output
    assert (skill / "SKILL.md").read_text() == _markdown()


def test_compact_cli_resolves_only_the_requested_private_workspace(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require the correct requester before selecting a private workspace."""
    library.paths.config_path.write_text(
        "agents:\n  helper:\n    display_name: Helper\n    private:\n      per: user\nmodels:\n  default:\n    provider: openai\n    id: test-model\n",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(library.paths.storage_root))
    library.config.agents["helper"].private = AgentPrivateConfig(per="user")
    requester = "@requester:example.org"
    identity = ToolExecutionIdentity("matrix", "helper", requester, None, None, None, None)
    private_root = resolve_agent_runtime("helper", library.config, library.paths, identity).workspace.root / "skills"
    _skill(private_root)
    runner = CliRunner()
    options = ["skills", "compact", "--agent", "helper", "--config", str(library.paths.config_path)]
    missing = runner.invoke(app, options)
    assert missing.exit_code == 1
    assert "requires --requester" in missing.output
    other = runner.invoke(app, [*options, "--requester", "@different:example.org", "-s", "deploy-checks"])
    assert other.exit_code == 1
    assert "No matching workspace skill" in other.output
    _install(monkeypatch)
    selected = runner.invoke(app, [*options, "--requester", requester])
    assert selected.exit_code == 0
    assert "deploy-checks: dry_run" in selected.output
    assert not library.root.exists()

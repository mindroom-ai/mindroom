"""Operator compaction reads scoped evidence and replaces only validated learner-owned skills."""

from __future__ import annotations

import errno
import json
import os
import stat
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
from mindroom.path_confinement import MAX_READ_BYTES, open_directory_within_root, read_regular_file_within_root
from mindroom.providers import registry
from mindroom.providers.openai.schema import strict_response_schema
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.skill_learning import compact as compaction
from mindroom.skill_learning.compact import CompactedSkill, CompactedSupportFile, compact_skills
from mindroom.skill_learning.library import MAX_LEARNED_SKILL_TOTAL_BYTES, MAX_LEARNED_SUPPORT_FILE_CHARS
from mindroom.skill_learning.tree import inventory_skill_tree
from mindroom.skill_learning.validation import SkillEditError
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, build_requester_execution_identity
from tests.conftest import install_model_providers
from tests.fakes.scripted_model import Await, ScriptedModel, answer

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path
    from typing import Any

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


def _plan(skill_md: str | None = None, support_files: dict[str, str] | None = None) -> CompactedSkill:
    return CompactedSkill(
        skill_md=skill_md if skill_md is not None else _markdown(),
        support_files=[
            CompactedSupportFile(path=path, content=content) for path, content in (support_files or {}).items()
        ],
        summary="Kept the rollout marker.",
    )


def test_compaction_uses_a_strict_openai_output_schema() -> None:
    """Both OpenAI wires share this schema converter; nested support file objects must also be closed and required."""

    def check(node: Any) -> int:  # noqa: ANN401 - a JSON Schema node
        if isinstance(node, list):
            return sum(map(check, node))
        if not isinstance(node, dict):
            return 0
        is_object = node.get("type") == "object"
        if is_object:
            assert node["additionalProperties"] is False
            assert set(node["properties"]) == set(node["required"])
            assert "default" not in node
        return is_object + sum(map(check, node.values()))

    assert check(strict_response_schema(CompactedSkill)) == 2
    assert set(CompactedSkill.model_fields) == {
        name for name, field in CompactedSkill.model_fields.items() if field.is_required()
    }


def _install(
    monkeypatch: pytest.MonkeyPatch,
    plan: CompactedSkill | None = None,
    *,
    alias: str = "default",
) -> ScriptedModel:
    plan = plan or _plan()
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
    skill.chmod(0o750)
    (skill / "guides").mkdir()
    (skill / "guides/marker.md").write_text("Staged marker format: INI.")
    (skill / "guides/marker.md").chmod(0o644)
    (skill / "guides").chmod(0o700)
    (skill / "references" / "nested").mkdir(parents=True)
    (skill / "references" / "nested" / "old.md").write_text("An obsolete reference.")
    (skill / "empty").mkdir()
    (skill / "binary.dat").write_bytes(b"\x00\xff")
    (skill / ".note").write_text("Local note.")
    (skill / "binary.dat").chmod(0o640)
    (skill / "run.sh").write_text("#!/bin/sh\n# Old checks")
    (skill / "run.sh").chmod(0o755)
    (skill / ".protected").mkdir()
    (skill / ".protected" / "note").write_text("Keep me private.")
    (skill / ".protected").chmod(0o700)
    (skill / ".note").chmod(0o600)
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
    original, original_usage, original_inode = _snapshot(skill), usage.read_bytes(), skill.stat().st_ino
    plan = _plan(support_files={"guides/marker.md": "Staged marker format: YAML.", "run.sh": "#!/bin/sh\n# New checks"})
    model = _install(monkeypatch, plan)

    # An already-open file should still refer to the old inode, not an in-place rewrite.
    with (skill / "SKILL.md").open("rb") as old_markdown:
        [result] = await compact_skills(library.config, library.paths, "helper", apply=True)
        assert old_markdown.read() == original["SKILL.md"]

    assert result.status == "applied"
    assert result.backup_path is not None
    assert result.backup_path == library.root / ".backups" / result.backup_path.parent.name / skill.name
    assert result.backup_path.parent.name.endswith("Z")
    assert result.backup_path.stat().st_ino == original_inode
    assert _snapshot(result.backup_path) == original
    assert _snapshot(skill) == {
        "SKILL.md": plan.skill_md.encode(),
        "guides": None,
        "guides/marker.md": b"Staged marker format: YAML.",
        ".note": b"Local note.",
        ".protected": None,
        ".protected/note": b"Keep me private.",
        "binary.dat": b"\x00\xff",
        "run.sh": b"#!/bin/sh\n# New checks",
    }
    assert usage.read_bytes() == original_usage
    assert stat.S_IMODE((skill / "run.sh").stat().st_mode) == 0o755
    assert stat.S_IMODE((skill / "binary.dat").stat().st_mode) == 0o640
    assert stat.S_IMODE((skill / ".note").stat().st_mode) == 0o600
    assert stat.S_IMODE((skill / "guides/marker.md").stat().st_mode) == 0o644
    for tree in (skill, result.backup_path):
        assert stat.S_IMODE(tree.stat().st_mode) == 0o750
        assert stat.S_IMODE((tree / "guides").stat().st_mode) == 0o700
        assert stat.S_IMODE((tree / ".protected").stat().st_mode) == 0o700
    assert result.after is not None
    assert result.after.support_files == 3
    assert (
        result.after.total_bytes
        == len(plan.skill_md.encode()) + sum(len(item.content.encode()) for item in plan.support_files) + 2
    )
    prompt = model.requests[0].messages[-1].get_content_string()
    assert "Keep me private." not in prompt
    assert "Opaque assets (preserved unchanged; 1 files, 2 bytes): 'binary.dat'" in prompt
    # A later scan does not discover the backups as skills.
    [skipped] = await compact_skills(library.config, library.paths, "helper")
    assert skipped.status == "skipped"


@pytest.mark.asyncio
async def test_apply_streams_preserved_hidden_files(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """A multi-chunk hidden file keeps its bytes and mode without a whole-file read."""
    skill = _skill(library.root)
    path = ".cache/blob.bin"
    blob = skill / path
    blob.parent.mkdir()
    data = bytes(range(256)) * 600
    blob.write_bytes(data)
    blob.chmod(0o640)
    read = Mock(wraps=read_regular_file_within_root)
    monkeypatch.setattr(compaction, "read_regular_file_within_root", read)
    _install(monkeypatch)

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "applied", result.error
    assert path not in [call.args[1] for call in read.call_args_list]
    assert blob.read_bytes() == data
    assert stat.S_IMODE(blob.stat().st_mode) == 0o640


def test_staging_stops_at_the_combined_preserved_file_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A preserved file that grows after inventory cannot exhaust the staging budget."""
    source, staged = tmp_path / "source", tmp_path / "staged"
    source.mkdir()
    staged.mkdir()
    first, second = ".first", ".second"
    (source / first).write_bytes(b"1234")
    (source / second).write_bytes(b"5678")
    monkeypatch.setattr(compaction, "MAX_READ_BYTES", 8)

    with open_directory_within_root(source) as src_fd, open_directory_within_root(staged) as dst_fd:
        tree = inventory_skill_tree(src_fd, include_hidden=True)
        (source / second).write_bytes(b"56789")
        with pytest.raises(SkillEditError, match="too large to compact with backup"):
            compaction._copy_entries(src_fd, dst_fd, tree, (first, second))

    assert _snapshot(staged) == {first: b"1234"}


@pytest.mark.asyncio
async def test_apply_counts_hidden_files_against_backup_cap(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """An oversized tree is refused before model setup, even when only a hidden file pushes it over the cap."""
    skill = _skill(library.root)
    markdown = skill / "SKILL.md"
    original_inode = skill.stat().st_ino
    blob = skill / ".cache.bin"
    with blob.open("wb") as output:
        output.truncate(MAX_READ_BYTES - markdown.stat().st_size + 1)
    build_model = Mock(side_effect=AssertionError("Backup size must be checked before building the model."))
    monkeypatch.setattr(registry, "build_model_provider", build_model)

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error == "Skill is too large to compact with backup (64 MiB limit)."
    assert result.backup_path is None
    assert skill.stat().st_ino == original_inode
    assert not (library.root / ".backups").exists()
    build_model.assert_not_called()


def _simulate_cross_user_compaction(skill: Path, monkeypatch: pytest.MonkeyPatch) -> dict[int, tuple[int, int]]:
    """Give the skill root, its existing entries, and freshly created entries distinct owners without root."""
    live = skill.stat()
    original_inodes = {live.st_ino, *(path.stat().st_ino for path in skill.rglob("*"))}
    owners = {live.st_ino: (live.st_uid + 1, live.st_gid + 1)}
    fstat = os.fstat

    def simulated_fstat(fd: int) -> os.stat_result:
        status = fstat(fd)
        if status.st_dev != live.st_dev or (status.st_ino in original_inodes and status.st_ino not in owners):
            return status
        uid, gid = owners.get(status.st_ino, (live.st_uid + 2, live.st_gid + 2))
        return os.stat_result((*status[:4], uid, gid, *status[6:]))

    def simulated_fchown(fd: int, uid: int, gid: int) -> None:
        status = fstat(fd)
        assert status.st_ino not in original_inodes, "Ownership must never be updated on the live tree."
        owners[status.st_ino] = (uid, gid)
        if status.st_mode & stat.S_ISGID:
            os.fchmod(fd, stat.S_IMODE(status.st_mode) & ~stat.S_ISGID)

    monkeypatch.setattr(os, "fstat", simulated_fstat)
    monkeypatch.setattr(os, "fchown", simulated_fchown)
    return owners


@pytest.mark.asyncio
@pytest.mark.parametrize("setgid", [0, stat.S_ISGID])
async def test_apply_preserves_ownership_and_directory_setgid(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    setgid: int,
) -> None:
    """Retained entries keep their individual owners and modes; new entries inherit from the skill root."""
    skill = _skill(library.root)
    skill.chmod(0o750 | setgid)
    guides = skill / "guides"
    guides.mkdir()
    guides.chmod(0o700 | setgid)
    if setgid and not all(path.stat().st_mode & stat.S_ISGID for path in (skill, guides)):
        pytest.skip("The test filesystem does not support directory setgid.")
    (guides / "marker.md").write_text("Original guidance.")
    (skill / "opaque.dat").write_bytes(b"\xff")
    retained = {path.relative_to(skill): path.stat() for path in skill.rglob("*")}
    owners = _simulate_cross_user_compaction(skill, monkeypatch)
    skill_owner = owners[skill.stat().st_ino]
    _install(monkeypatch, _plan(support_files={"guides/marker.md": "Updated guidance.", "guides/new/note.md": "New."}))

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "applied", result.error
    assert result.backup_path is not None
    for path in (result.backup_path.parent, result.backup_path.parent.parent):
        status = path.stat()
        assert owners[status.st_ino] == skill_owner
        assert stat.S_IMODE(status.st_mode) == 0o700
    for root in (skill, result.backup_path):
        status = root.stat()
        assert owners[status.st_ino] == skill_owner
        assert stat.S_IMODE(status.st_mode) == 0o750 | setgid
        for relative, original in retained.items():
            status = (root / relative).stat()
            assert owners.get(status.st_ino, (status.st_uid, status.st_gid)) == (original.st_uid, original.st_gid)
            assert stat.S_IMODE(status.st_mode) == stat.S_IMODE(original.st_mode)
    new_directory = (skill / "guides/new").stat()
    assert owners[new_directory.st_ino] == skill_owner
    assert new_directory.st_mode & stat.S_ISGID == setgid
    assert owners[(skill / "guides/new/note.md").stat().st_ino] == skill_owner


@pytest.mark.parametrize("failure", ["stamp", "staging"])
@pytest.mark.asyncio
async def test_apply_refuses_unpreservable_ownership(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """Do not swap the live tree if the stamp directory or replacement cannot preserve ownership."""
    skill = _skill(library.root)
    skill.chmod(0o750)
    guides = skill / "guides"
    guides.mkdir()
    (guides / "marker.md").write_text("Original guidance.")
    guides.chmod(0o500)  # The failure must still clean up a directory whose mode has already been restored.
    before = _snapshot(skill)
    paths = [skill, *skill.rglob("*")]
    original_metadata = [path.stat() for path in paths]
    owners = _simulate_cross_user_compaction(skill, monkeypatch)
    skill_owner = owners[skill.stat().st_ino]
    chown = os.fchown

    def refuse_chown(fd: int, uid: int, gid: int) -> None:
        if (
            (uid, gid) == skill_owner
            and stat.S_ISDIR(os.fstat(fd).st_mode)
            and (
                (failure == "stamp" and (library.root / ".backups").stat().st_ino != os.fstat(fd).st_ino)
                or (failure == "staging" and "new.md" in os.listdir(fd))
            )
        ):
            raise PermissionError(errno.EPERM, "Cannot change ownership")
        chown(fd, uid, gid)

    monkeypatch.setattr(os, "fchown", refuse_chown)
    _install(monkeypatch, _plan(support_files={"guides/marker.md": "Updated guidance.", "new.md": "New."}))

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert "preserve owner, group" in result.error
    assert _snapshot(skill) == before
    # Exclude atime: just reading the skill can update it.
    for path, original in zip(paths, original_metadata, strict=True):
        current = path.stat()
        assert current[:7] == original[:7]
        assert (current.st_mtime_ns, current.st_ctime_ns) == (original.st_mtime_ns, original.st_ctime_ns)
    assert list(library.root.glob(".compact-*")) == []
    assert result.backup_path is None
    assert list((library.root / ".backups").iterdir()) == []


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


@pytest.mark.parametrize("trigger", ["bytes", "chars", "count"])
@pytest.mark.asyncio
async def test_support_bloat_is_sufficient(library: _Library, monkeypatch: pytest.MonkeyPatch, trigger: str) -> None:
    """Each support-file cap can independently cause compaction of a short SKILL.md."""
    skill = _skill(library.root, markdown=_markdown())
    if trigger == "bytes":
        content = "🪴\n" * 7_000
        assert len(content) < MAX_LEARNED_SUPPORT_FILE_CHARS
        assert 2 * len(content.encode()) > MAX_LEARNED_SKILL_TOTAL_BYTES
        for number in range(2):
            (skill / f"details-{number}.txt").write_bytes(content.encode())
    elif trigger == "chars":
        (skill / "details.txt").write_text("x" * 17_000)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("data", ["é".encode() * 9_000, b"x" * 17_000 + b"\0", b"x" * 17_000 + b"\xff"])
async def test_support_file_character_cap_is_for_utf8_text(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    data: bytes,
) -> None:
    """Opaque files and multibyte text under the character cap do not trigger compaction."""
    skill = _skill(library.root, markdown=_markdown())
    (skill / "details").write_bytes(data)
    model = _install(monkeypatch)

    [result] = await compact_skills(library.config, library.paths, "helper")

    assert result.status == "skipped"
    assert not model.requests


@pytest.mark.parametrize(
    ("plan", "refusal"),
    [
        (_plan(skill_md=_markdown(body="a" * 12_001)), "character cap"),
        (_plan(support_files={"text.txt": "🪴" * 16_000}), "byte cap"),
        (_plan(support_files={f"{i}.txt": "text" for i in range(7)}), "count cap"),
        (_plan(support_files={"text.txt": "a" * 16_001}), "oversized support"),
        (_plan(support_files={"text.txt": "-----BEGIN PRIVATE KEY-----"}), "literal credential"),
        (_plan(skill_md=_markdown("wrong-name")), "name must be exactly"),
        (_plan(skill_md=_markdown(flags="")), "learned: true"),
        (_plan(skill_md=_markdown(flags="learned: true, pinned: true")), "learned: true"),
        (_plan(support_files={"../outside.txt": "wrong"}), "safe POSIX"),
        (_plan(support_files={"SKILL.md": "wrong"}), "reserved"),
        (_plan(support_files={"notes": "file", "notes/checks.md": "nested"}), "conflicts"),
        (_plan(support_files={"assets/opaque.dat": "wrong"}), "protected entry"),
        (_plan(support_files={"assets": "wrong"}), "protected entry"),
        (_plan(support_files={"new/" + "é" * 128: "too long"}), "255 UTF-8 bytes"),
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
    (skill / "assets").mkdir()
    (skill / "assets" / "opaque.dat").write_bytes(b"\xff")
    (skill / "prior.txt").write_text("Keep intact on failure.")
    before = _snapshot(library.root.parent)
    _install(monkeypatch, plan)

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert refusal in result.error
    assert _snapshot(library.root.parent) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["write", "rename", 1, 2, 3], ids=["write", "rename", "root", "stamp", "backups"])
async def test_apply_rolls_back_failed_replacement(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | int,
) -> None:
    """Staging, publishing, and syncing any of the swap directories can fail without losing the original tree."""
    skill = _skill(library.root)
    (skill / "old.txt").write_text("Don't delete this until the replacement is committed.")
    original = _snapshot(skill)
    original_inode = skill.stat().st_ino
    _install(monkeypatch, _plan(support_files={"new.txt": "replacement"}))
    write, rename, fsync = compaction._write, os.rename, os.fsync
    synced = 0

    def refuse_write(fd: int, path: str, data: bytes | Iterable[bytes], *, owner: os.stat_result, mode: int) -> None:
        if path == "new.txt":
            raise OSError(errno.ENOSPC, "staging write failed")
        write(fd, path, data, owner=owner, mode=mode)

    def refuse_swap(src: str, dst: str, **kwargs: int) -> None:
        if src.startswith(".compact-stage-") and dst == skill.name:
            raise OSError(errno.EIO, "publishing staged skill failed")
        rename(src, dst, **kwargs)

    def refuse_fsync(fd: int) -> None:
        nonlocal synced
        if (skill / "new.txt").is_file():
            synced += 1
            if synced == failure:
                raise OSError(errno.EIO, "syncing swap directories failed")
        fsync(fd)

    if failure == "write":
        monkeypatch.setattr(compaction, "_write", refuse_write)
    elif failure == "rename":
        monkeypatch.setattr(os, "rename", refuse_swap)
    else:
        monkeypatch.setattr(os, "fsync", refuse_fsync)
    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert "failed" in result.error
    assert result.backup_path is None
    assert _snapshot(skill) == original
    assert skill.stat().st_ino == original_inode
    assert list((library.root / ".backups").iterdir()) == []
    assert list(library.root.glob(".compact-*")) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["symlink", "fifo"])
async def test_apply_refuses_special_entries_without_following_them(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    """Special entries, including hidden ones, cannot be opened or silently lost during apply."""
    skill = _skill(library.root)
    special = skill / ".special"
    if entry == "symlink":
        special.symlink_to(skill.parent / "not-there")
    else:
        os.mkfifo(special)
    original = (skill / "SKILL.md").read_bytes(), special.lstat()
    model = _install(monkeypatch)
    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert "unsupported entries" in result.error
    assert ((skill / "SKILL.md").read_bytes(), special.lstat()) == original
    assert not model.requests
    assert not (library.root / ".backups").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("cap", ["byte", "count"])
async def test_preserved_opaque_assets_count_toward_caps(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    apply: bool,
    cap: str,
) -> None:
    """The combined replacement and preserved assets may exceed caps even if each separately fits."""
    skill = _skill(library.root)
    if cap == "byte":
        (skill / "asset").write_bytes(b"\0" * 63_990)
        plan = _plan()
    else:
        for index in range(6):
            (skill / f"asset-{index}").write_bytes(b"\xff")
        plan = _plan(support_files={"extra.txt": "one too many"})
    before = _snapshot(library.root)
    _install(monkeypatch, plan)
    [result] = await compact_skills(library.config, library.paths, "helper", apply=apply)

    assert result.status == "error"
    assert result.error is not None
    assert f"{cap} cap" in result.error
    assert _snapshot(library.root) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("lookahead_exhausted", [False, True])
async def test_evidence_redacts_credentials_before_clipping(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    lookahead_exhausted: bool,
) -> None:
    """A URL's password cannot escape when its @ is past either the excerpt or its lookahead."""
    skill = _skill(library.root)
    credential = "https://user:supersecret"
    boundary = 24_000 - len(credential)
    url = credential + ("x" * 900 if lookahead_exhausted else "") + "@example.com/path"
    (skill / "setup.txt").write_text("Safe observation.".ljust(boundary) + url + "\n")
    model = _install(monkeypatch)
    [result] = await compact_skills(library.config, library.paths, "helper")

    assert result.status == "dry_run"
    prompt = model.requests[0].messages[-1].get_content_string()
    assert "Safe observation." in prompt
    assert "supersecret" not in prompt
    assert "https://user:" not in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["deploy_check", "Transcribe"])
async def test_apply_preserves_adopted_skill_names(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """Adopted skills retain the exact existing name, regardless of the creation slug rules."""
    skill = _skill(library.root, markdown=_markdown(name, body="Old guidance.\n" * 1_000))
    plan = _plan(_markdown(name))
    _install(monkeypatch, plan)
    [result] = await compact_skills(library.config, library.paths, "helper", skill_names=[name], apply=True)

    assert result.name == name
    assert result.status == "applied"
    assert (skill / "SKILL.md").read_text() == plan.skill_md


@pytest.mark.asyncio
async def test_apply_refuses_a_changed_tree(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never overwrite a support file changed while the model was running."""
    skill = _skill(library.root)
    original = (skill / "SKILL.md").read_bytes()
    reference = skill / "details.txt"
    reference.write_text("Original rule.")

    async def edit_reference() -> None:
        reference.write_text("Someone else just edited this rule.")

    out = _plan()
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


def test_diff_splits_only_at_newlines() -> None:
    """The CLI diff keeps a vertical tab inside a newline-terminated line."""
    before, after = "First check\vOld rule", "First check\vNew rule"
    diff = compaction._diff(_markdown(body=before), _markdown(body=after))
    assert "\\ No newline at end of file" not in diff
    assert f"-{before}\n+{after}\n" in diff


def test_compact_cli(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the real command in preview and write modes against a temporary config."""
    library.paths.config_path.write_text(
        "agents:\n  helper:\n    display_name: Helper\nmodels:\n  default:\n    provider: openai\n    id: test-model\n",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(library.paths.storage_root))
    old_line = "Check stage\vThen check logs."
    skill = _skill(library.root, markdown=_markdown(body=f"{old_line}\n" + "Generic advice.\n" * 950))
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
    assert f"-{old_line}\n" in preview.output
    assert "\\ No newline at end of file" not in preview.output
    assert (skill / "SKILL.md").read_bytes() == original
    assert not (library.root / ".backups").exists()

    _install(monkeypatch)
    applied = runner.invoke(app, [*options, "--apply"])
    assert applied.exit_code == 0, applied.output
    assert "applied" in applied.output
    assert "Backup:" in applied.output
    assert "+++" not in applied.output
    assert (skill / "SKILL.md").read_text() == _markdown()


@pytest.mark.parametrize("routing", [{}, {"CUSTOMER_ID": "customer-test", "ACCOUNT_ID": "account-test"}])
def test_compact_cli_resolves_only_the_requested_private_workspace(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    routing: dict[str, str],
) -> None:
    """Find a private workspace under the same tenant and account as a normal runtime request."""
    library.paths.config_path.write_text(
        "agents:\n  helper:\n    display_name: Helper\n    private:\n      per: user\nmodels:\n  default:\n    provider: openai\n    id: test-model\n",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(library.paths.storage_root))
    for key, value in routing.items():
        monkeypatch.setenv(key, value)
    paths = resolve_runtime_paths(
        config_path=library.paths.config_path,
        storage_path=library.paths.storage_root,
        process_env=routing,
    )
    library.config.agents["helper"].private = AgentPrivateConfig(per="user")
    requester = "@requester:example.org"
    identity = build_requester_execution_identity(agent_name="helper", runtime_paths=paths, requester_id=requester)
    private_root = resolve_agent_runtime("helper", library.config, paths, identity).workspace.root / "skills"
    skill = _skill(private_root)
    if routing:
        default_identity = build_requester_execution_identity(
            agent_name="helper",
            runtime_paths=library.paths,
            requester_id=requester,
        )
        unscoped = resolve_agent_runtime("helper", library.config, library.paths, default_identity).workspace.root
        unscoped_skill = _skill(unscoped / "skills")
        unscoped_original = (unscoped_skill / "SKILL.md").read_bytes()
    runner = CliRunner()
    options = ["skills", "compact", "--agent", "helper", "--config", str(library.paths.config_path)]
    missing = runner.invoke(app, options)
    assert missing.exit_code == 1
    assert "requires --requester" in missing.output
    other = runner.invoke(app, [*options, "--requester", "@different:example.org", "-s", "deploy-checks"])
    assert other.exit_code == 1
    assert "No matching workspace skill" in other.output
    _install(monkeypatch)
    selected = runner.invoke(app, [*options, "--requester", requester, "--apply", "-s", "deploy-checks"])
    assert selected.exit_code == 0, selected.output
    assert "deploy-checks: applied" in selected.output
    assert (skill / "SKILL.md").read_text() == _markdown()
    if routing:
        assert (unscoped_skill / "SKILL.md").read_bytes() == unscoped_original
    assert not library.root.exists()

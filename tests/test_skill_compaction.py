"""Operator compaction reads scoped evidence and replaces only validated learner-owned skills."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import stat
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from mindroom.atomic_file import atomic_write_file_at
from mindroom.cli.main import app
from mindroom.config.agent import AgentConfig, AgentPrivateConfig
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.database import StoreDatabaseConfig
from mindroom.config.main import Config
from mindroom.config.models import ModelConfig
from mindroom.constants import resolve_runtime_paths
from mindroom.database_runtime import get_pinned_database_settings
from mindroom.llm.errors import (
    QUOTA_EXHAUSTED,
    TLS_CERTIFICATE_ERROR,
    TOKENS_PER_MINUTE,
    ContextWindowExceeded,
    ProviderError,
    RateLimited,
)
from mindroom.providers import registry
from mindroom.providers.openai.schema import strict_response_schema
from mindroom.redaction import REDACTED, REDACTION_FAILED
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage
from mindroom.session_storage.types import ConversationSession
from mindroom.skill_learning import compact as compaction
from mindroom.skill_learning.auto_compact import (
    AUTO_COMPACTION_COOLDOWN_SECONDS,
    AutoCompactionOutcome,
    compact_recent_oversized_skill,
)
from mindroom.skill_learning.compact import CompactedSkill, CompactedSupportFile, compact_skills
from mindroom.skill_learning.library import MAX_LEARNED_SKILL_TOTAL_BYTES, MAX_LEARNED_SUPPORT_FILE_CHARS
from mindroom.skill_learning.tools import SkillChange, manage_skill_in_chat
from mindroom.skill_learning.validation import SkillEditError
from mindroom.tool_system.worker_routing import ToolExecutionIdentity, build_requester_execution_identity
from mindroom.usage.stats import collect_admin_usage
from mindroom.usage.storage import SYSTEM_USAGE_ENTITY
from tests.fakes.scripted_model import Await, ScriptedModel, answer, usage
from tests.support.postgres import postgres_schema_target
from tests.support.sessions import seed_session_row
from tests.support.turn_mocks import install_model_providers

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from pathlib import Path
    from typing import Any, BinaryIO

    from mindroom.constants import RuntimePaths

_NOW = datetime(2026, 12, 1, tzinfo=UTC)
_STAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"
_IDENTITY = ToolExecutionIdentity("matrix", "helper", "@user:example.test", "!room:example.test", None, None, "session")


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
        assert not node.keys() & {"maxLength", "minLength", "maxItems"}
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
@pytest.mark.parametrize(("window", "support_count"), [(128_000, 1), (1_000_000, 4)])
async def test_large_context_reads_long_skill_and_support_files(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    window: int,
    support_count: int,
) -> None:
    """A 116 KB SKILL.md and up to ~545 KB of evidence fit in one model call."""
    library.config.models["default"].context_window = window
    markdown = _markdown(
        body="Legacy instructions.\n" * 5_500 + 'ssh testbox "export PASSWORD=example"\nLast markdown rule.',
    )
    skill = _skill(library.root, markdown=markdown)
    support = [
        "Supporting evidence.\n" * 5_100 + f"Last rule in support file {index}.\n" for index in range(support_count)
    ]
    credential_block = '```yaml\npassword: &shared "anchored-example"\ntoken: !standalone-example\n```\n'
    support[0] = credential_block + support[0]
    for index, text in enumerate(support):
        (skill / f"support-{index}.md").write_text(text)
    replacement = _plan(_markdown(body="Last markdown rule."))
    model = _install(monkeypatch, replacement)

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "applied", result.error
    assert not result.truncated
    [request] = model.requests
    prompt = request.messages[-1].get_content_string()
    assert markdown.replace("PASSWORD=example", f"PASSWORD={REDACTED}") in prompt
    assert "PASSWORD=example" not in prompt
    masked_support = support[0].replace('&shared "anchored-example"', REDACTED).replace("!standalone-example", REDACTED)
    assert masked_support in prompt
    assert "anchored-example" not in prompt
    assert "standalone-example" not in prompt
    assert all(text in prompt for text in support[1:])
    assert (skill / "SKILL.md").read_text() == replacement.skill_md


@pytest.mark.asyncio
@pytest.mark.parametrize("tail", ["ambiguous-heading", "literal-credential", "yaml-block"])
async def test_long_evidence_that_cannot_be_safely_redacted_is_not_applied(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    tail: str,
) -> None:
    """Withholding evidence beyond 64 KiB must not look like a complete, safe rewrite."""
    used_library.config.models["default"].context_window = 128_000
    skill = _skill(used_library.root)
    _use(used_library.root, **{"deploy-checks": 0})
    prefix = "Prior supporting rule.\n" * 3_500
    credential = "example phrase" if tail == "yaml-block" else "glpat-" + "a1" * 12
    if tail == "yaml-block":
        section = f"password: |-\n  {credential}\n"
        masked = prefix + f"password: {REDACTED}"
    elif tail == "ambiguous-heading":
        section = "When asked for a password:\n\n"
        masked = prefix + section + REDACTED
    else:
        section = f"{credential}\n"
        masked = REDACTION_FAILED
    (skill / "runbook.md").write_text(prefix + section + "Always keep the trailing rule.\n")
    before = _snapshot(used_library.root)
    model = _install(monkeypatch)

    [preview] = await compact_skills(used_library.config, used_library.paths, "helper")

    assert preview.status == "dry_run"
    assert preview.truncated
    prompt = model.requests[0].messages[-1].get_content_string()
    assert "File truncated" in prompt
    assert "Always keep the trailing rule." not in prompt
    assert credential not in prompt
    assert masked in prompt

    [refused] = await compact_skills(used_library.config, used_library.paths, "helper", apply=True)
    assert refused.status == "error"
    assert refused.truncated
    assert (await _auto(used_library)).status == "none"
    assert len(model.requests) == 1
    assert _snapshot(used_library.root) == before


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param("# comment\n  |-\n  synthetic-value", id="comment"),
        pytest.param("&a # comment\n  synthetic-value", id="anchor-comment"),
        pytest.param("&shared\n  |-\n    synthetic-value", id="anchored-block"),
        pytest.param("&a\n  synthetic-value", id="anchored-plain"),
        pytest.param("&a   \n  synthetic-value", id="anchor-trailing-spaces"),
        pytest.param("!str\n  |-\n    synthetic-value", id="tagged-block"),
    ],
)
def test_later_yaml_credentials_leave_skill_evidence_incomplete(library: _Library, tail: str) -> None:
    """A later-line credential is withheld and marks the evidence as truncated even with room in the budget."""
    markdown = _markdown(body=f"password: {tail}\nLast rule.")
    skill = _skill(library.root, markdown=markdown)
    text_sizes = {"SKILL.md": len(markdown.encode())}
    skill_fd = os.open(skill, os.O_RDONLY | os.O_DIRECTORY)
    try:
        evidence, truncated = compaction.prepare_skill_evidence(skill_fd, text_sizes, frozenset(), 0, 4_000)
    finally:
        os.close(skill_fd)

    assert truncated
    assert f"password: {REDACTED}\n[File truncated: evidence limit or redaction.]" in evidence
    assert "synthetic-value" not in evidence
    assert "Last rule." not in evidence


@pytest.mark.asyncio
async def test_auto_compaction_fits_multilingual_evidence_by_character_count(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later multibyte references must not crowd out earlier files when all decoded text fits."""
    used_library.config.models["default"].context_window = 72_500
    markdown = _markdown(body="Legacy instructions.\n" * 1_800)
    skill = _skill(used_library.root, markdown=markdown)
    _use(used_library.root, **{"deploy-checks": 0})
    first = "Supporting evidence.\n" * 2_850 + "Last rule in the first reference.\n"
    second = "手順を確認する。\n" * 3_500
    (skill / "first.md").write_text(first, encoding="utf-8")
    (skill / "second.md").write_text(second, encoding="utf-8")
    model = _install(monkeypatch)

    result = await _auto(used_library)

    assert result.status == "applied", result.error
    [request] = model.requests
    prompt = request.messages[-1].get_content_string()
    assert markdown in prompt
    assert first in prompt
    assert second in prompt


@pytest.mark.parametrize(
    ("window", "budget"),
    [(None, 64_000), (1_000, 8_000), (200_000, 400_000), (300_000, 600_000), (1_000_000, 800_000)],
)
def test_evidence_budget_scales_with_context_window(window: int | None, budget: int) -> None:
    """Keep existing smaller budgets and let large-context models read more in one shot."""
    assert compaction.evidence_budget(window) == budget


@pytest.mark.asyncio
async def test_truncation_preview_refusal_and_forced_apply(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """A short context still previews a proposal but cannot silently apply it."""
    library.config.models["default"].context_window = 4_000
    _skill(library.root)
    before = _snapshot(library.root)

    _install(monkeypatch)
    [preview] = await compact_skills(library.config, library.paths, "helper")
    assert preview.status == "dry_run"
    assert preview.truncated
    assert "+Use the staged rollout marker." in preview.diff

    [refused] = await compact_skills(library.config, library.paths, "helper", apply=True)
    assert refused.status == "error"
    assert refused.truncated
    assert refused.error is not None
    assert all(hint in refused.error for hint in ("truncated", "--model", "--force"))
    assert _snapshot(library.root) == before

    _install(monkeypatch)
    [applied] = await compact_skills(library.config, library.paths, "helper", apply=True, force=True)
    assert applied.status == "applied", applied.error
    assert applied.truncated


@pytest.mark.asyncio
async def test_omitted_file_marks_evidence_truncated(library: _Library, monkeypatch: pytest.MonkeyPatch) -> None:
    """Headers alone can exhaust the budget even if no individual file needs clipping."""
    library.config.models["default"].context_window = 4_000
    skill = _skill(library.root, markdown=_markdown())
    for index in range(300):
        (skill / f"observation-{index:03d}.txt").touch()
    model = _install(monkeypatch)

    [result] = await compact_skills(library.config, library.paths, "helper")

    assert result.status == "dry_run"
    assert result.truncated
    prompt = model.requests[0].messages[-1].get_content_string()
    assert "Remaining skill files omitted" in prompt
    assert "File truncated" not in prompt


@pytest.mark.asyncio
async def test_apply_backs_up_text_and_replaces_files_in_place(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Back up the old text, atomically replace files, and leave directories and other entries in place."""
    # Usage alone also makes a skill eligible, even after a human has rewritten its frontmatter.
    skill = _skill(library.root, markdown=_markdown(body="Generic advice.\n" * 950, flags=""))
    old_files = {"run.sh": b"#!/bin/sh\n# Old checks", "obsolete/nested/old.md": b"An obsolete reference."}
    preserved = {".note": b"Local note.", "assets/binary.dat": b"\x00\xff", "assets/.private/note": b"Keep private."}
    for name, data in (old_files | preserved).items():
        path = skill / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (skill / "empty").mkdir()
    (skill / "link").symlink_to("../outside")
    modes = {"SKILL.md": 0o640, "run.sh": 0o755, ".note": 0o600, "assets": 0o750}
    for name, mode in modes.items():
        (skill / name).chmod(mode)
    usage = library.root / ".usage.json"
    usage.write_text(json.dumps({"deploy-checks": {"created_by": "learner", "last_used_at": "2026-02-01T00:00:00Z"}}))
    original_usage = usage.read_bytes()
    old_files["SKILL.md"] = (skill / "SKILL.md").read_bytes()
    fifo = skill / "fifo"
    os.mkfifo(fifo)
    retained = [skill, skill / "assets", skill / "empty", skill / "link", fifo, *(skill / name for name in preserved)]
    inodes = [path.lstat().st_ino for path in retained]
    plan = _plan(support_files={"run.sh": "#!/bin/sh\n# New checks", "new/tip.md": "New."})
    model = _install(monkeypatch, plan)

    # An already-open file should still refer to the old inode, not an in-place rewrite.
    with (skill / "SKILL.md").open("rb") as old_markdown:
        [result] = await compact_skills(library.config, library.paths, "helper", apply=True)
        assert old_markdown.read() == old_files["SKILL.md"]

    assert result.status == "applied", result.error
    assert result.backup_path is not None
    assert result.backup_path == library.root / ".backups" / result.backup_path.parent.name / skill.name
    assert [path.lstat().st_ino for path in retained] == inodes
    assert (skill / "link").readlink().as_posix() == "../outside"
    assert fifo.is_fifo()
    assert _snapshot(result.backup_path) == {"obsolete": None, "obsolete/nested": None, **old_files}
    assert not (skill / "obsolete").exists()
    for path in (result.backup_path, result.backup_path.parent, result.backup_path.parent.parent):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
    for name, mode in modes.items():
        assert stat.S_IMODE((skill / name).stat().st_mode) == mode
    for name in ("SKILL.md", "run.sh"):
        assert stat.S_IMODE((result.backup_path / name).stat().st_mode) == modes[name]
    for name, data in preserved.items():
        assert (skill / name).read_bytes() == data
    assert (skill / "SKILL.md").read_text() == plan.skill_md
    assert (skill / "run.sh").read_text() == "#!/bin/sh\n# New checks"
    assert (skill / "new/tip.md").read_text() == "New."
    assert stat.S_IMODE((skill / "new/tip.md").stat().st_mode) == 0o644
    assert usage.read_bytes() == original_usage
    prompt = model.requests[0].messages[-1].get_content_string()
    assert "Keep private." not in prompt
    assert "Opaque assets (preserved unchanged; 1 files, 2 bytes): 'assets/binary.dat'" in prompt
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
    assert not result.truncated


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
        (_plan(support_files={"text.txt": "a" * 16_001}), "16001 characters; the character cap is 16000"),
        (_plan(support_files={"text.txt": "-----BEGIN PRIVATE KEY-----"}), "literal credential"),
        (_plan(skill_md=_markdown("wrong-name")), "name must be exactly"),
        (_plan(skill_md=_markdown(flags="")), "learned: true"),
        (_plan(skill_md=_markdown(flags="learned: true, pinned: true")), "learned: true"),
        (_plan(support_files={"../outside.txt": "wrong"}), "safe POSIX"),
        (_plan(support_files={"SKILL.md": "wrong"}), "reserved"),
        (_plan(support_files={"notes": "file", "notes/checks.md": "nested"}), "conflicts"),
        (_plan(support_files={"assets/opaque.dat": "wrong"}), "protected entry"),
        (_plan(support_files={"assets": "wrong"}), "protected entry"),
        (_plan(support_files={"link/file.txt": "wrong"}), "protected entry"),
        (_plan(support_files={"PRIOR.txt": "wrong"}), "conflicts with an existing file"),
        (_plan(support_files={"prior.txt/nested": "wrong"}), "conflicts with an existing file"),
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
    (skill / "link").symlink_to("../outside")
    (skill / "prior.txt").write_text("Keep intact on failure.")
    before = _snapshot(library.root.parent)
    model = ScriptedModel([answer(plan.model_dump_json(), chunk=4096) for _ in range(2)])
    install_model_providers(monkeypatch, {"default": model})

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "error"
    assert result.error is not None
    assert refusal in result.error
    assert _snapshot(library.root.parent) == before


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
    model = ScriptedModel([answer(plan.model_dump_json()) for _ in range(2)])
    install_model_providers(monkeypatch, {"default": model})
    [result] = await compact_skills(library.config, library.paths, "helper", apply=apply)

    assert result.status == "error"
    assert result.error is not None
    assert f"{cap} cap" in result.error
    if cap == "byte":
        assert f"{63_990 + len(plan.skill_md.encode())} bytes" in result.error
        assert "byte cap is 64000" in result.error
    else:
        assert "7 support files" in result.error
        assert "count cap is 6" in result.error
    assert _snapshot(library.root) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("lookahead_exhausted", [False, True])
async def test_evidence_redacts_credentials_before_clipping(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    lookahead_exhausted: bool,
) -> None:
    """A URL's password cannot escape when its @ is past either the excerpt or its lookahead."""
    library.config.models["default"].context_window = 4_000
    credential = "https://user:supersecret"
    url = credential + ("x" * (900 if lookahead_exhausted else 100)) + "@example.com/path"
    body = "Safe observation.".ljust(7_750) + url + "\n" + "Old rule.\n" * 500
    _skill(library.root, markdown=_markdown(body=body))
    model = _install(monkeypatch)
    [result] = await compact_skills(library.config, library.paths, "helper")

    assert result.status == "dry_run"
    prompt = model.requests[0].messages[-1].get_content_string()
    assert result.truncated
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
        "agents:\n  helper:\n    display_name: Helper\nmodels:\n  default:\n    provider: openai\n    id: test-model\n    context_window: 4000\n",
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
    assert "Unknown agent: unknown" in unknown.output
    options = [*command, *config, "--agent", "helper", "-s", "deploy-checks"]
    unknown_model = runner.invoke(app, [*options, "--model", "unknown"])
    assert unknown_model.exit_code == 1
    assert "Unknown model alias 'unknown'" in unknown_model.output

    _install(monkeypatch)
    preview = runner.invoke(app, [*options, "--dry-run", "--diff"])
    assert preview.exit_code == 0, preview.output
    assert "dry_run" in preview.output
    assert "WARNING: Compaction evidence truncated." in preview.output
    assert "bytes" in preview.output
    assert "support files" in preview.output
    assert "+Use the staged rollout marker." in preview.output
    assert f"-{old_line}\n" in preview.output
    assert "\\ No newline at end of file" not in preview.output
    assert (skill / "SKILL.md").read_bytes() == original
    assert not (library.root / ".backups").exists()

    _install(monkeypatch)
    applied = runner.invoke(app, [*options, "--apply", "--force"])
    assert applied.exit_code == 0, applied.output
    assert "applied" in applied.output
    assert "WARNING: Compaction evidence truncated." in applied.output
    assert "Backup:" in applied.output
    assert "+++" not in applied.output
    assert (skill / "SKILL.md").read_text() == _markdown()


def test_compact_cli_records_usage_in_configured_postgres(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    postgres_journal_url: str,
) -> None:
    """The CLI's paid preview reaches the admin ledger without an orchestrator pin."""
    target = postgres_schema_target(postgres_journal_url, prefix="skill_compaction")
    library.paths.config_path.write_text(
        "agents:\n  helper:\n    display_name: Helper\nmodels:\n  default:\n    provider: openai\n    id: test-model\n"
        "session_storage:\n  backend: postgres\n  database_url_env: TEST_DATABASE_URL\n"
        f"  postgres_schema: {target.schema}\n",
    )
    monkeypatch.setenv("MINDROOM_STORAGE_PATH", str(library.paths.storage_root))
    monkeypatch.setenv("TEST_DATABASE_URL", target.database_url)
    _skill(library.root)
    model = ScriptedModel([answer(_plan().model_dump_json(), usage(100, 10))])
    install_model_providers(monkeypatch, {"default": model})

    preview = CliRunner().invoke(
        app,
        ["skills", "compact", "--agent", "helper", "--config", str(library.paths.config_path)],
    )

    assert preview.exit_code == 0, preview.output
    assert "dry_run" in preview.output
    paths = resolve_runtime_paths(
        config_path=library.paths.config_path,
        storage_path=library.paths.storage_root,
        process_env={"TEST_DATABASE_URL": target.database_url},
    )
    assert get_pinned_database_settings(paths) is None
    library.config.session_storage = StoreDatabaseConfig(
        backend="postgres",
        database_url_env="TEST_DATABASE_URL",
        postgres_schema=target.schema,
    )
    report = collect_admin_usage(config=library.config, runtime_paths=paths, include_requests=True)
    [row] = report.request_breakdown
    assert (row.entity, row.kind, row.totals.input_tokens) == (SYSTEM_USAGE_ENTITY, "skill_learning", 100)
    assert not list(paths.storage_root.rglob("*.db"))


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


@pytest.fixture
def used_library(library: _Library) -> _Library:
    """Seed the conversation that owns automatic compaction's usage."""
    storage = create_session_storage("helper", library.config, library.paths, execution_identity=_IDENTITY)
    seed_session_row(storage, ConversationSession(session_id="session", kind="agent", owner_id="helper"))
    return library


def _use(root: Path, **ages: int | None) -> None:
    records = {name: {"created_at": _NOW.isoformat()} for name in ages}
    for name, age in ages.items():
        if age is not None:
            records[name]["last_used_at"] = (_NOW - timedelta(days=age)).isoformat()
    (root / ".usage.json").write_text(json.dumps(records))


async def _auto(
    library: _Library,
    *,
    timeout_seconds: float = 5,
    can_apply: Callable[[], bool] = lambda: True,
    now: datetime = _NOW,
) -> AutoCompactionOutcome:
    return await compact_recent_oversized_skill(
        library.config,
        library.paths,
        "helper",
        skills_root=library.root,
        model_name="default",
        session_id="session",
        identity=_IDENTITY,
        can_apply=can_apply,
        timeout_seconds=timeout_seconds,
        now=now,
    )


def test_repair_feedback_sizes_a_draft_that_is_too_large_to_echo() -> None:
    """Size diagnostics include opaque assets and UTF-8 byte length even when the draft is omitted."""
    draft = _plan(
        "é" * 6_000,
        {"notes.md": "a" * 8_001, "large.md": "界" * 75_000, **{f"other-{i}.md": "b" for i in range(8)}, "tiny.md": ""},
    )
    feedback = compaction._repair_feedback(
        draft,
        SkillEditError("Too many support files."),
        opaque_count=2,
        opaque_bytes=123,
        headroom=200_000,
    )

    assert "6,000 SKILL.md characters (cap 12,000)" in feedback
    assert f"245,132 total UTF-8 bytes (cap {MAX_LEARNED_SKILL_TOTAL_BYTES:,})" in feedback
    assert "13 support files including preserved assets (cap 6)" in feedback
    assert "\n- 'large.md': 75,000 characters\n- 'notes.md': 8,001 characters" in feedback
    assert "tiny.md" not in feedback
    assert "Rejected draft" not in feedback


@pytest.mark.parametrize("credential_rejection", [False, True])
def test_repair_feedback_only_names_safe_support_paths(credential_rejection: bool) -> None:
    """Credential-like and binary paths stay hidden; a credential refusal hides every path."""
    safe_path = "references/runbook.md"
    unsafe_paths = ("glpat-" + "a1" * 12 + ".md", "password=synthetic-value.md", "binary\0.md")
    draft = _plan(_markdown(body="A substantive rule.\n" * 30), dict.fromkeys((safe_path, *unsafe_paths), "A rule."))
    detail = f"Line 1 of {safe_path} looks like a literal credential." if credential_rejection else "Draft too large."
    feedback = compaction._repair_feedback(
        draft,
        SkillEditError(detail),
        opaque_count=0,
        opaque_bytes=0,
        headroom=10_000,
    )

    assert (safe_path in feedback) is not credential_rejection
    assert all(path not in feedback for path in unsafe_paths)
    assert feedback.count("[redacted path]") == (4 if credential_rejection else 3)
    assert "Rejected draft" not in feedback


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first",
    ["stub", "overshoot", "credential", "unsafe-draft", "too-large-draft", "crowded-draft", "invalid-path"],
)
async def test_cli_repairs_a_validation_refusal(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    first: str,
) -> None:
    """Append useful validation feedback, but never echo unchecked, stub or oversize drafts."""
    skill = _skill(library.root)
    draft = _plan(_markdown(body="A substantive rule.\n" * 30))
    credential = "glpat-" + "a1" * 12
    if first == "stub":
        draft.skill_md = "# Deploy checks"
    elif first == "credential":
        draft.support_files = [CompactedSupportFile(path="details.txt", content=credential)]
    elif first == "invalid-path":
        draft.support_files = [CompactedSupportFile(path="/references/runbook.md", content="Keep this rule.")]
    else:
        draft.skill_md += "Instructions.\n" * (7_000 if first == "too-large-draft" else 1_000)
        if first == "unsafe-draft":  # The size error arrives before validation checks the summary or contents.
            draft.summary = credential
        if first == "crowded-draft":
            library.config.models["default"].context_window = 10_000
    valid = _plan(support_files={"references/runbook.md": "Keep this rule."} if first == "invalid-path" else None)
    model = ScriptedModel([answer(plan.model_dump_json(), chunk=4096) for plan in (draft, valid)])
    install_model_providers(monkeypatch, {"default": model})

    [result] = await compact_skills(library.config, library.paths, "helper", apply=True)

    assert result.status == "applied", result.error
    assert (skill / "SKILL.md").read_text() == valid.skill_md
    if first == "invalid-path":
        assert (skill / "references/runbook.md").read_text() == "Keep this rule."
    initial_request, repair_request = model.requests
    for request in (initial_request, repair_request):
        assert request.overrides.prompt_cache is False
        assert request.overrides.prompt_cache_ttl is None
        system = request.messages[0]
        assert system.role == "system"
        assert (
            "For an existing skill, keep its `description` verbatim unless it no longer accurately "
            "tells the agent when to load the skill." in system.get_content_string()
        )
    initial = initial_request.messages[-1].get_content_string()
    repair = repair_request.messages[-1].get_content_string()
    assert repair.startswith(initial + "\n\nRepair")
    feedback = repair[len(initial) :]
    assert f"{len(draft.skill_md):,} SKILL.md characters" in feedback
    assert (draft.model_dump_json() in feedback) is (first in {"overshoot", "invalid-path"})
    assert credential not in feedback
    expected = {
        "stub": "frontmatter",
        "credential": "literal credential",
        "invalid-path": "relative to the skill",
    }.get(first, "character cap is 12000")
    assert expected in feedback


@pytest.mark.asyncio
async def test_cli_dry_run_records_each_attempt_as_system_usage(
    library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid first answer is billed before repair, without editing skill files."""
    _skill(library.root)
    before = _snapshot(library.root)

    def request_usage() -> list[tuple[str, str | None, str, int]]:
        report = collect_admin_usage(config=library.config, runtime_paths=library.paths, include_requests=True)
        assert report.session_count == 0
        return [(row.entity, row.user_id, row.kind, row.totals.input_tokens) for row in report.request_breakdown]

    first = (SYSTEM_USAGE_ENTITY, None, "skill_learning", 100)
    repaired = (SYSTEM_USAGE_ENTITY, None, "skill_learning", 150)

    async def check_first_attempt() -> None:
        assert request_usage() == [first]

    model = ScriptedModel(
        [
            answer("not a plan", usage(100, 10)),
            [Await(check_first_attempt), *answer(_plan().model_dump_json(), usage(150, 20))],
        ],
    )
    install_model_providers(monkeypatch, {"default": model})

    [preview] = await compact_skills(library.config, library.paths, "helper")

    assert preview.status == "dry_run", preview.error
    assert sorted(request_usage()) == [first, repaired]
    assert _snapshot(library.root) == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "directory"),
    [
        pytest.param(RateLimited("Throttled", provider="Synthetic"), None, id="rate-limit"),
        pytest.param(
            ProviderError("Quota exhausted", provider="Synthetic", status_code=402, code=QUOTA_EXHAUSTED),
            None,
            id="quota-exhausted",
        ),
        pytest.param(
            ProviderError("Untrusted certificate", provider="Synthetic", code=TLS_CERTIFICATE_ERROR),
            None,
            id="tls",
        ),
        pytest.param(
            ContextWindowExceeded("Request exceeds tokens per minute", provider="Synthetic", code=TOKENS_PER_MINUTE),
            "deploy-checks",
            id="request-too-large",
        ),
    ],
)
async def test_auto_distinguishes_provider_failures_from_request_size(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    error: ProviderError,
    directory: str | None,
) -> None:
    """Only a failure that a smaller input could avoid should penalize the selected skill here."""
    _skill(used_library.root)
    _use(used_library.root, **{"deploy-checks": 0})

    async def fail_request() -> None:
        raise error

    model = ScriptedModel([[Await(fail_request)]])
    install_model_providers(monkeypatch, {"default": model})
    result = await _auto(used_library)
    assert len(model.requests) == 1
    assert result.status == "error"
    assert result.directory == directory
    assert result.retry_model == ("default" if directory is not None else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("second", ["invalid", "timeout", "retired", "too-late"])
async def test_auto_repair_bills_completed_calls_without_publishing_invalid_output(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    second: str,
) -> None:
    """The repair shares the original time and lifetime fences, but each finished call is billed."""
    _skill(used_library.root)
    _use(used_library.root, **{"deploy-checks": 0})
    before = _snapshot(used_library.root)
    loop = asyncio.get_running_loop()
    real_time = loop.time
    offset = 0
    retired = False
    monkeypatch.setattr(loop, "time", lambda: real_time() + offset)

    async def finish_first() -> None:
        nonlocal offset, retired
        offset = 31 if second == "too-late" else 20
        retired = second == "retired"

    async def time_out() -> None:
        nonlocal offset
        # Past the whole plan's deadline, but well before a fresh per-attempt timeout would expire.
        offset = 61
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        pytest.fail("Repair did not share the first attempt's deadline")

    turns = [[Await(finish_first), *answer("unparseable", usage(100, 10))]]
    if second == "invalid":
        turns.append(answer(_plan(_markdown("wrong-name")).model_dump_json(), usage(150, 20)))
    elif second == "timeout":
        turns.append([Await(time_out)])
    model = ScriptedModel(turns)
    install_model_providers(monkeypatch, {"default": model})

    result = await _auto(used_library, timeout_seconds=60, can_apply=lambda: not retired)

    assert result.status == "error"
    assert result.error is not None
    expected = {"invalid": "name must be exactly", "timeout": "TimeoutError"}.get(second, "valid compaction plan")
    assert expected in result.error
    assert _snapshot(used_library.root) == before
    assert len(model.requests) == (2 if second in {"timeout", "invalid"} else 1)
    report = collect_admin_usage(config=used_library.config, runtime_paths=used_library.paths, include_requests=True)
    assert sorted(row.totals.input_tokens for row in report.request_breakdown) == (
        [100, 150] if second == "invalid" else [100]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("auto", [False, True], ids=["cli", "auto"])
async def test_apply_rolls_back_support_writes_before_publishing_markdown(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    auto: bool,
) -> None:
    """A failed support write preserves live instructions and undoes support changes in either apply path."""
    skill = _skill(used_library.root)
    _use(used_library.root, **{"deploy-checks": 0})
    existing = skill / "rules.md"
    existing.write_text("Keep this rule.\n")
    existing.chmod(0o640)
    obsolete = skill / "old.md"
    obsolete.write_text("Still used by the original instructions.\n")
    (skill / "empty").mkdir()
    before = _snapshot(skill)
    plan = _plan(
        support_files={
            "rules.md": "New rule.\n",
            "empty/new/note.md": "New note.\n",
            "references/nested/blocked.md": "Cannot write here.\n",
        },
    )
    _install(monkeypatch, plan)
    failure = PermissionError("References are read-only")

    def fail_write(fd: int, filename: str, *, file_mode: int, replace: bool) -> AbstractContextManager[BinaryIO]:
        if filename == "blocked.md":
            assert (skill / "SKILL.md").read_bytes() == before["SKILL.md"]
            assert obsolete.exists()
            assert existing.read_text() == "New rule.\n"
            assert (skill / "empty/new/note.md").is_file()
            raise failure
        return atomic_write_file_at(fd, filename, file_mode=file_mode, replace=replace)

    monkeypatch.setattr(compaction, "atomic_write_file_at", fail_write)
    if auto:
        result = await _auto(used_library)
    else:
        [result] = await compact_skills(used_library.config, used_library.paths, "helper", apply=True)

    assert result.status == "error"
    assert str(failure) in (result.error or "")
    assert _snapshot(skill) == before
    assert stat.S_IMODE(existing.stat().st_mode) == 0o640


@pytest.mark.asyncio
async def test_auto_compacts_only_the_hottest_eligible_skill_and_prunes_its_backups(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A recent load, ownership, and bloat are all necessary; automatic backups stay isolated."""
    root = used_library.root
    for name, flags in [
        ("deploy-checks", "learned: true"),
        ("tied", "learned: true"),
        ("older", "learned: true"),
        ("cold", "learned: true"),
        ("unused", "learned: true"),
        ("pinned", "learned: true, pinned: true"),
        ("human", "learned: false"),
    ]:
        _skill(root, directory=name, markdown=_markdown(name, "Advice.\n" * 2000, flags=flags))
    _skill(root, directory="small", markdown=_markdown("small"))
    _use(root, **{"deploy-checks": 2}, tied=2, older=3, cold=15, unused=None, pinned=0, human=0, small=0)
    backup_root = root / ".backups"
    auto_backups = backup_root / "auto" / "deploy-checks"
    operator = backup_root / "20200101T000000000000Z" / "deploy-checks"
    operator.mkdir(parents=True)
    (operator / "SKILL.md").write_text("Operator backup.")
    for day in range(1, 8):
        old = auto_backups / f"202001{day:02d}T000000000000Z" / "references"
        old.mkdir(parents=True)
        (old / "rule.md").write_text("Old notes.")
    (auto_backups / "20200101T000000000000Z" / "link").symlink_to(operator, target_is_directory=True)
    before = {path: data for path, data in _snapshot(root).items() if not path.startswith(".backups")}
    model = _install(monkeypatch)

    result = await _auto(used_library)

    assert result.status == "applied", result.error
    assert result.directory == "deploy-checks"
    assert len(model.requests) == 1
    assert result.backup_path is not None
    assert result.backup_path.parent == auto_backups
    assert result.backup_path.name == _NOW.strftime(_STAMP_FORMAT)
    assert (result.backup_path / "SKILL.md").read_bytes() == before["deploy-checks/SKILL.md"]
    assert sorted(p.name for p in auto_backups.iterdir()) == [
        *(f"202001{day:02d}T000000000000Z" for day in range(4, 8)),
        result.backup_path.name,
    ]
    assert (operator / "SKILL.md").read_text() == "Operator backup."
    before["deploy-checks/SKILL.md"] = _markdown().encode()
    assert {path: data for path, data in _snapshot(root).items() if not path.startswith(".backups")} == before


@pytest.mark.asyncio
async def test_auto_skips_incomplete_or_impossible_evidence(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Don't pay for truncated evidence or leave other eligible skills waiting behind an oversize asset."""
    root = used_library.root
    _skill(root, directory="long", markdown=_markdown("long", "Detailed evidence.\n" * 1000))
    opaque = _skill(root, directory="opaque", markdown=_markdown("opaque"))
    (opaque / "asset.bin").write_bytes(b"\0" * (MAX_LEARNED_SKILL_TOTAL_BYTES + 1))
    _use(root, long=2, opaque=1)
    model = _install(monkeypatch, _plan(_markdown("long")))
    used_library.config.models["default"].context_window = 4_000
    assert (await _auto(used_library)).status == "none"
    assert not model.requests

    used_library.config.models["default"].context_window = 128_000
    retried = await _auto(used_library)
    assert retried.status == "applied"
    assert retried.directory == "long"
    assert len(model.requests) == 1


@pytest.mark.asyncio
async def test_auto_backup_enforces_workspace_cooldown_across_fresh_attempts(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different eligible skill waits for the exact daily boundary without any runner state."""
    root = used_library.root
    _skill(root)
    second = _skill(root, directory="other", markdown=_markdown("other", "Advice.\n" * 2_000))
    _use(root, **{"deploy-checks": 0}, other=1)
    used_library.config.agents["helper"].skill_learning.cooldown_seconds = 0
    first_model = _install(monkeypatch)
    assert (await _auto(used_library)).status == "applied"
    assert len(first_model.requests) == 1

    eligible_at = _NOW + timedelta(seconds=AUTO_COMPACTION_COOLDOWN_SECONDS)
    future_stamp = (eligible_at + timedelta(days=1)).strftime(_STAMP_FORMAT)
    (root / ".backups" / "auto" / "unrelated" / future_stamp).mkdir(parents=True)
    (root / ".backups" / "auto" / "unrelated" / "20261301T000000000000Z").mkdir()
    second_model = _install(monkeypatch, _plan(_markdown("other")))
    assert (await _auto(used_library, now=eligible_at - timedelta(microseconds=1))).status == "none"
    assert not second_model.requests
    assert (await _auto(used_library, now=eligible_at)).status == "applied"
    assert len(second_model.requests) == 1
    assert (second / "SKILL.md").read_text() == _markdown("other")


@pytest.mark.asyncio
async def test_failed_backup_copy_never_evicts_a_complete_auto_backup(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disk exhaustion after a partial copy removes only the new, unusable backup."""
    root = used_library.root
    skill = _skill(root)
    reference = skill / "references" / "rule.md"
    reference.parent.mkdir()
    reference.write_text("Retain the rollout check.")
    live_before = _snapshot(skill)
    _use(root, **{"deploy-checks": 0})
    backup_root = root / ".backups" / "auto" / skill.name
    for days in range(1, 6):
        stamp = (_NOW - timedelta(days=days)).strftime(_STAMP_FORMAT)
        backup = backup_root / stamp
        backup.mkdir(parents=True)
        (backup / "SKILL.md").write_text(_markdown(body=f"Previous revision {days}."))
    before = _snapshot(backup_root)
    incomplete = backup_root / _NOW.strftime(_STAMP_FORMAT)
    failure = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def fail_copy(fd: int, filename: str, *, file_mode: int, replace: bool) -> AbstractContextManager[BinaryIO]:
        if filename == reference.name:
            assert (incomplete / "SKILL.md").read_bytes() == live_before["SKILL.md"]
            raise failure
        return atomic_write_file_at(fd, filename, file_mode=file_mode, replace=replace)

    _install(monkeypatch)
    monkeypatch.setattr(compaction, "atomic_write_file_at", fail_copy)
    result = await _auto(used_library)

    assert result.status == "error"
    assert str(failure) in (result.error or "")
    assert _snapshot(backup_root) == before
    assert _snapshot(skill) == live_before
    assert result.directory is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("publish_errno", "directory"),
    [(errno.ENOSPC, None), (errno.EACCES, "deploy-checks")],
    ids=["workspace-full", "skill-permission-error"],
)
async def test_auto_prunes_backups_even_when_every_publish_fails(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    publish_errno: int,
    directory: str | None,
) -> None:
    """Failed publication still makes a recovery backup; keep only the newest five."""
    root = used_library.root
    skill = _skill(root)
    original = (skill / "SKILL.md").read_bytes()
    _use(root, **{"deploy-checks": 0})
    publish_error = OSError(publish_errno, os.strerror(publish_errno))
    monkeypatch.setattr(compaction, "_publish_replacement", Mock(side_effect=publish_error))
    stamps = [_NOW + timedelta(days=day) for day in range(7)]
    backup_root = root / ".backups" / "auto" / skill.name
    model = ScriptedModel([answer(_plan().model_dump_json()) for _ in stamps])
    install_model_providers(monkeypatch, {"default": model})
    for count, now in enumerate(stamps, start=1):
        result = await _auto(used_library, now=now)
        assert result.status == "error"
        assert result.directory == directory
        assert result.retry_model is None
        assert str(publish_error) in (result.error or "")
        assert (skill / "SKILL.md").read_bytes() == original
        assert len(list(backup_root.iterdir())) == min(count, 5)
    assert sorted(entry.name for entry in backup_root.iterdir()) == [now.strftime(_STAMP_FORMAT) for now in stamps[-5:]]


@pytest.mark.asyncio
@pytest.mark.parametrize("publish_fails", [False, True], ids=["applied", "publish-failed"])
async def test_auto_keeps_the_current_backup_even_with_future_stamps(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    publish_fails: bool,
) -> None:
    """Clock skew must not delete the complete recovery copy returned or reported by this attempt."""
    root = used_library.root
    skill = _skill(root)
    original = (skill / "SKILL.md").read_bytes()
    _use(root, **{"deploy-checks": 0})
    backup_root = root / ".backups" / "auto" / skill.name
    future_stamps = [(_NOW + timedelta(days=day)).strftime(_STAMP_FORMAT) for day in range(1, 6)]
    invalid_stamp = "20990230T000000000000Z"
    for stamp in [*future_stamps, invalid_stamp]:
        (backup_root / stamp).mkdir(parents=True)
    publish_error = OSError("Cannot publish replacement")
    if publish_fails:
        monkeypatch.setattr(compaction, "_publish_replacement", Mock(side_effect=publish_error))
    _install(monkeypatch)

    result = await _auto(used_library)

    if publish_fails:
        assert result.status == "error"
        assert result.error is not None
        prefix = "Could not finish applying compaction; restore text files from "
        assert result.error.startswith(prefix)
        reported = result.error.removeprefix(prefix).removesuffix(f": {publish_error}")
        backup = root / reported
    else:
        assert result.status == "applied", result.error
        assert result.backup_path is not None
        backup = result.backup_path
    assert backup == backup_root / _NOW.strftime(_STAMP_FORMAT)
    assert (backup / "SKILL.md").read_bytes() == original
    assert {entry.name for entry in backup_root.iterdir()} == {backup.name, *future_stamps[1:], invalid_stamp}


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_plan", [False, True], ids=["conflict", "invalid-plan"])
async def test_auto_releases_library_during_inference_and_bills_a_lost_write(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
    invalid_plan: bool,
) -> None:
    """A chat edit can land during inference; bill the result even when validation or apply refuses it."""
    skill = _skill(used_library.root)
    support = skill / "rules.md"
    support.write_text("Original rule.")
    _use(used_library.root, **{"deploy-checks": 0})

    async def edit_during_inference() -> None:
        result = await manage_skill_in_chat(
            used_library.config,
            used_library.paths,
            "helper",
            used_library.root,
            SkillChange("patch", "deploy-checks", file_path="rules.md", old_string="Original", new_string="Better"),
        )
        assert json.loads(result)["success"]

    plan = _plan(_markdown("wrong-name")) if invalid_plan else _plan()
    model = ScriptedModel([[Await(edit_during_inference), *answer(plan.model_dump_json(), usage(100, 10))]])
    install_model_providers(monkeypatch, {"default": model})
    result = await _auto(used_library)

    assert result.status == ("error" if invalid_plan else "changed"), result.error
    assert support.read_text() == "Better rule."
    assert not (used_library.root / ".backups").exists()
    report = collect_admin_usage(config=used_library.config, runtime_paths=used_library.paths, include_requests=True)
    [row] = report.request_breakdown
    assert row.kind == "skill_learning"
    assert row.user_id == _IDENTITY.requester_id


@pytest.mark.asyncio
async def test_auto_honors_memory_policy_timeout_and_apply_fence(
    used_library: _Library,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deny the memory destination and refuse writes on either timeout or retirement during inference."""
    _skill(used_library.root)
    _use(used_library.root, **{"deploy-checks": 0})
    before = _snapshot(used_library.root)
    used_library.config.ai_policy = AIPolicyConfig(default="any", purposes={"memory": []})
    builder = Mock(side_effect=AssertionError("Built a disallowed adapter"))
    monkeypatch.setattr(registry, "_build_adapter", builder)
    denied = await _auto(used_library)
    assert denied.status == "error"
    assert "blocked for memory" in (denied.error or "")
    builder.assert_not_called()
    used_library.config.ai_policy = None

    install_model_providers(monkeypatch, {"default": ScriptedModel([[Await(asyncio.Event().wait)]])})
    timeout = await _auto(used_library, timeout_seconds=0.05)
    assert timeout.status == "error"
    assert timeout.error == "TimeoutError"
    retired = False

    async def retire() -> None:
        nonlocal retired
        retired = True

    model = ScriptedModel([[Await(retire), *answer(_plan().model_dump_json())]])
    install_model_providers(monkeypatch, {"default": model})
    assert (await _auto(used_library, can_apply=lambda: not retired)).status == "cancelled"
    assert _snapshot(used_library.root) == before

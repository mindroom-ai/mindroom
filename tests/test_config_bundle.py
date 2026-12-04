"""Configuration bundle installation preserves complete, validated trees."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import TextIO

import pytest

from mindroom.config.bundle import _BundleChange, classify_bundle_change, install_config_bundle
from mindroom.config.main import CONFIG_LOAD_USER_ERROR_TYPES
from mindroom.config.runtime import load_config
from mindroom.constants import resolve_runtime_paths
from mindroom.file_watcher import _any_watched_path_changed, _paths_mtime_snapshot


def _bundle(path: Path, prompt: str = "First prompt") -> Path:
    path.mkdir()
    (path / "prompts").mkdir()
    (path / "config.yaml").write_text(
        "agents: !include agents.yaml\nmodels: {default: {provider: openai, id: test-model}}\n",
    )
    (path / "agents.yaml").write_text(
        "helper:\n  display_name: Helper\n  instructions:\n    - !include_text prompts/helper.md\n",
    )
    (path / "prompts/helper.md").write_text(prompt)
    (path / ".env").write_text("MATRIX_SERVER_NAME=example.org\n")
    return path


def _snapshot(path: Path) -> dict[str, bytes]:
    return {str(item.relative_to(path)): item.read_bytes() for item in path.rglob("*") if item.is_file()}


def _untouched_identity(path: Path) -> tuple[int, ...]:
    """Return the stat fields a rewrite or replacement would change; reads may still advance atime."""
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_mode, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def test_install_complete_tree_and_native_receipt(tmp_path: Path) -> None:
    """The installed tree must contain nested sources and load with its own environment."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    receipt = install_config_bundle(source, target, process_env={})
    runtime = resolve_runtime_paths(config_path=target / "config.yaml", process_env={})
    loaded = load_config(runtime)
    assert receipt.status == "installed"
    assert receipt.fingerprint == loaded.source_fingerprint
    assert loaded.agents["helper"].instructions == ["First prompt"]
    assert runtime.env_value("MATRIX_SERVER_NAME") == "example.org"
    assert _snapshot(source).items() <= _snapshot(target).items()


def test_unchanged_bundle_keeps_active_and_previous(tmp_path: Path) -> None:
    """Retries must not rotate away the previous revision or touch active inode/mtime."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    previous = _snapshot(tmp_path / "active.previous")
    identity = _untouched_identity(target)
    assert install_config_bundle(source, target, process_env={}).status == "unchanged"
    assert _untouched_identity(target) == identity
    assert _snapshot(tmp_path / "active.previous") == previous


@pytest.mark.parametrize("failure", ["nested_include", "validation", "copy", "publish", "metadata"])
def test_failed_candidate_preserves_active_and_previous(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    """No failed candidate may destroy either usable revision."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    active = _snapshot(target)
    previous = _snapshot(tmp_path / "active.previous")
    (source / "prompts/helper.md").write_text("Third prompt")
    if failure == "nested_include":
        (source / "agents.yaml").write_text("helper: !include missing.yaml\n")
    elif failure == "validation":
        (source / "agents.yaml").write_text("helper: {unknown_setting: true}\n")
    elif failure == "copy":

        def fail_copy(*_args: object, **_kwargs: object) -> None:
            msg = "copy failed"
            raise OSError(msg)

        monkeypatch.setattr(shutil, "copytree", fail_copy)
    elif failure == "metadata":
        write_text = Path.write_text

        def fail_metadata(path: Path, data: str, *args: object, **kwargs: object) -> int:
            if path.name == ".mindroom-bundle.json":
                msg = "metadata failed"
                raise OSError(msg)
            return write_text(path, data, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", fail_metadata)
    else:
        rename = Path.rename

        def fail_publish(path: Path, destination: Path) -> Path:
            if destination == target and "stage" in path.name:
                msg = "publish failed"
                raise OSError(msg)
            return rename(path, destination)

        monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(CONFIG_LOAD_USER_ERROR_TYPES):
        install_config_bundle(source, target, process_env={})
    assert _snapshot(target) == active
    assert _snapshot(tmp_path / "active.previous") == previous


def test_initialize_only_preserves_authored_edits_and_changed_source(tmp_path: Path) -> None:
    """Bootstrap restart must keep edits even when source changes or disappears."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, initialize_only=True, process_env={})
    (target / "prompts/helper.md").write_text("Authored prompt")
    (source / "config.yaml").write_text("invalid: [")
    before = _snapshot(target)
    assert install_config_bundle(source, target, initialize_only=True, process_env={}).status == "initialized"
    assert _snapshot(target) == before
    assert not (tmp_path / "active.previous").exists()


def test_declared_revision_preserves_hot_install_and_rollback(tmp_path: Path) -> None:
    """A restart at the same revision retains hot updates and guarded rollback."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    first = install_config_bundle(source, target, initialize_only=True, revision="deploy-1", process_env={})
    assert first.status == "installed"
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "deploy-1"
    (source / "prompts/helper.md").write_text("Invalid on repeat")
    (source / "config.yaml").write_text("bad: [")
    assert install_config_bundle(source, target, initialize_only=True, revision="deploy-1", process_env={}).status == (
        "initialized"
    )
    hot = _bundle(tmp_path / "hot", "Hot prompt")
    install_config_bundle(hot, target, process_env={})
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "deploy-1"
    assert install_config_bundle(source, target, initialize_only=True, revision="deploy-1", process_env={}).status == (
        "initialized"
    )
    install_config_bundle(tmp_path / "active.previous", target, expected_digest=first.digest, process_env={})
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "deploy-1"
    assert install_config_bundle(source, target, initialize_only=True, revision="deploy-1", process_env={}).status == (
        "initialized"
    )


def test_new_revision_validates_and_updates_identical_tree_without_rotation(tmp_path: Path) -> None:
    """A metadata-only revision change leaves authored files and backups untouched, and a repeat rewrites nothing."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, revision="one", process_env={})
    config_identity = _untouched_identity(target / "config.yaml")
    assert install_config_bundle(source, target, initialize_only=True, revision="two", process_env={}).status == (
        "unchanged"
    )
    assert _untouched_identity(target / "config.yaml") == config_identity
    assert not (tmp_path / "active.previous").exists()
    metadata = (target / ".mindroom-bundle.json").read_text()
    assert json.loads(metadata)["revision"] == "two"
    assert metadata.endswith("\n")
    metadata_identity = _untouched_identity(target / ".mindroom-bundle.json")
    assert install_config_bundle(source, target, revision="two", process_env={}).status == "unchanged"
    assert _untouched_identity(target / ".mindroom-bundle.json") == metadata_identity


def test_new_revision_replaces_changed_managed_tree(tmp_path: Path) -> None:
    """A changed revision installs changed managed content and rotates the backup."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, initialize_only=True, revision="one", process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    assert install_config_bundle(source, target, initialize_only=True, revision="two", process_env={}).status == (
        "installed"
    )
    assert (target / "prompts/helper.md").read_text() == "Second prompt"
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "First prompt"
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "two"


def test_revision_ignores_incoming_metadata_and_reads_old_metadata(tmp_path: Path) -> None:
    """Incoming metadata cannot set active revision; digest-only records upgrade."""
    source = _bundle(tmp_path / "source")
    (source / ".mindroom-bundle.json").write_text('{"revision": "incoming"}')
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    assert "revision" not in json.loads((target / ".mindroom-bundle.json").read_text())
    assert install_config_bundle(source, target, initialize_only=True, revision="one", process_env={}).status == (
        "unchanged"
    )
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "one"


def test_identical_unmanaged_tree_requires_force_for_revision_adoption(tmp_path: Path) -> None:
    """A matching candidate cannot establish ownership of an unmanaged target implicitly."""
    source = _bundle(tmp_path / "source")
    target = _bundle(tmp_path / "active")
    before = _snapshot(target)
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, initialize_only=True, revision="one", process_env={})
    assert _snapshot(target) == before
    assert install_config_bundle(source, target, process_env={}).status == "unchanged"
    assert _snapshot(target) == before
    (source / "prompts/helper.md").write_text("Changed prompt")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, initialize_only=True, revision="two", process_env={})
    (source / "prompts/helper.md").write_text("First prompt")
    assert install_config_bundle(source, target, revision="one", force=True, process_env={}).status == "unchanged"
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "one"
    (source / "prompts/helper.md").write_text("Next prompt")
    assert install_config_bundle(source, target, process_env={}).status == "installed"


def test_identical_authored_drift_cannot_be_rebaselined_by_revision(tmp_path: Path) -> None:
    """A candidate matching authored edits cannot reset the managed baseline without force."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, revision="one", process_env={})
    original_metadata = (target / ".mindroom-bundle.json").read_bytes()
    (target / "prompts/helper.md").write_text("Authored prompt")
    (source / "prompts/helper.md").write_text("Authored prompt")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, initialize_only=True, revision="two", process_env={})
    assert (target / ".mindroom-bundle.json").read_bytes() == original_metadata
    (source / "prompts/helper.md").write_text("Next prompt")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Authored prompt")
    assert install_config_bundle(source, target, revision="two", force=True, process_env={}).status == "unchanged"
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "two"
    (source / "prompts/helper.md").write_text("Next prompt")
    assert install_config_bundle(source, target, process_env={}).status == "installed"


def test_new_revision_rejects_drift_and_unmanaged_target(tmp_path: Path) -> None:
    """Revision changes do not bypass authored drift or unmanaged target protection."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, revision="one", process_env={})
    (target / ".env").write_text("AUTHORED=keep\n")
    (source / "prompts/helper.md").write_text("New prompt")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, initialize_only=True, revision="two", process_env={})
    assert json.loads((target / ".mindroom-bundle.json").read_text())["revision"] == "one"
    unmanaged = _bundle(tmp_path / "unmanaged")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, unmanaged, initialize_only=True, revision="two", process_env={})


def test_revision_metadata_failure_preserves_old_value_and_allows_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failed metadata replacement preserves the prior revision for retry."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, revision="one", process_env={})
    original = (target / ".mindroom-bundle.json").read_bytes()
    replace = Path.replace

    def fail_replace(path: Path, destination: Path) -> Path:
        if destination == target / ".mindroom-bundle.json":
            msg = "metadata publication failed"
            raise OSError(msg)
        return replace(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError, match="metadata publication failed"):
            install_config_bundle(source, target, revision="two", process_env={})
    assert (target / ".mindroom-bundle.json").read_bytes() == original
    assert install_config_bundle(source, target, revision="two", process_env={}).status == "unchanged"


def test_partial_revision_metadata_write_keeps_old_value(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Partial metadata output cannot replace the last complete record."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, revision="one", process_env={})
    original = (target / ".mindroom-bundle.json").read_bytes()
    dump = json.dump

    def fail_dump(value: object, stream: TextIO) -> None:
        if isinstance(value, dict) and value.get("revision") == "two":
            assert len(list(tmp_path.glob(".active.metadata-*"))) == 1
            stream.write('{"digest":')
            msg = "metadata write failed"
            raise OSError(msg)
        dump(value, stream)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", fail_dump)
        with pytest.raises(OSError, match="metadata write failed"):
            install_config_bundle(source, target, revision="two", process_env={})
    assert (target / ".mindroom-bundle.json").read_bytes() == original
    assert not list(tmp_path.glob(".active.metadata-*"))


@pytest.mark.parametrize("revision", ["", " ", "line\nbreak", "x" * 129, "\ud800", 123])
def test_invalid_revision_is_rejected(tmp_path: Path, revision: object) -> None:
    """The native boundary rejects blank, control, oversized, and nonstring values."""
    source = _bundle(tmp_path / "source")
    with pytest.raises(ValueError, match="revision"):
        install_config_bundle(source, tmp_path / "active", revision=revision, process_env={})  # type: ignore[arg-type]


def test_changed_bundle_requires_force_after_authored_edits(tmp_path: Path) -> None:
    """Authored files must survive a new revision unless replacement is explicit."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (target / "prompts/helper.md").write_text("Authored prompt")
    (source / "prompts/helper.md").write_text("New revision")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, process_env={})
    assert (target / "prompts/helper.md").read_text() == "Authored prompt"
    install_config_bundle(source, target, force=True, process_env={})
    assert (target / "prompts/helper.md").read_text() == "New revision"
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "Authored prompt"


@pytest.mark.parametrize("config", ["../config.yaml", "/config.yaml"])
def test_config_must_stay_inside_bundle(tmp_path: Path, config: str) -> None:
    """Config selection must never validate a file outside the candidate tree."""
    with pytest.raises(ValueError, match="relative"):
        install_config_bundle(_bundle(tmp_path / "source"), tmp_path / "active", config=Path(config))


def test_reject_source_symlinks_without_touching_active(tmp_path: Path) -> None:
    """Copying a bundle must not follow outside links or change their targets."""
    source = _bundle(tmp_path / "source")
    outside = tmp_path / "outside"
    outside.write_text("Keep")
    (source / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        install_config_bundle(source, tmp_path / "active")
    assert outside.read_text() == "Keep"
    assert not (tmp_path / "active").exists()


@pytest.mark.parametrize("phase", ["publish", "rotate_previous"])
def test_interrupted_activation_recovers_on_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """A process exit between renames leaves complete trees recoverable on retry."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Third prompt")
    rename = Path.rename

    def interrupt(path: Path, destination: Path) -> Path:
        if (phase == "publish" and destination == target) or (
            phase == "rotate_previous" and destination == tmp_path / "active.previous"
        ):
            msg = "interrupted"
            raise SystemExit(msg)
        return rename(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(SystemExit):
            install_config_bundle(source, target, process_env={})
    install_config_bundle(source, target, process_env={})
    assert (target / "prompts/helper.md").read_text() == "Third prompt"
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "Second prompt"


def test_env_edits_require_force(tmp_path: Path) -> None:
    """Environment files participate in authored drift protection too."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (target / ".env").write_text("MATRIX_SERVER_NAME=authored.example.org\n")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, process_env={})
    assert "authored.example.org" in (target / ".env").read_text()


def test_activation_notifies_existing_mtime_watcher_even_with_reproducible_timestamps(tmp_path: Path) -> None:
    """Included file changes must reload even when artifact timestamps are all preserved."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    paths = [target / "config.yaml", target / "agents.yaml", target / "prompts/helper.md"]
    before = _paths_mtime_snapshot(paths)
    (source / "prompts/helper.md").write_text("Changed include")
    for path in paths:
        os.utime(source / path.relative_to(target), ns=(before[path], before[path]))
    install_config_bundle(source, target, process_env={})
    assert _any_watched_path_changed(before, _paths_mtime_snapshot([target / "config.yaml"]))


def test_previous_tree_is_a_supported_validated_rollback_source(tmp_path: Path) -> None:
    """Rollback reuses installation and retains the rejected revision for inspection."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    first = install_config_bundle(source, target, process_env={})
    assert first.previous_digest is None
    (source / "prompts/helper.md").write_text("Rejected revision")
    second = install_config_bundle(source, target, process_env={})
    assert second.previous_digest == first.digest
    assert install_config_bundle(source, target, process_env={}).previous_digest is None
    rollback = install_config_bundle(
        tmp_path / "active.previous",
        target,
        expected_digest=second.previous_digest,
        process_env={},
    )
    assert rollback.fingerprint == first.fingerprint
    assert (target / "prompts/helper.md").read_text() == "First prompt"
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "Rejected revision"


def test_reserved_metadata_cannot_be_selected_as_config(tmp_path: Path) -> None:
    """Installer metadata must never replace the very file validated as config."""
    source = _bundle(tmp_path / "source")
    (source / ".mindroom-bundle.json").write_text('{"agents": {}}')
    with pytest.raises(ValueError, match="reserved"):
        install_config_bundle(source, tmp_path / "active", config=Path(".mindroom-bundle.json"), process_env={})
    assert not (tmp_path / "active").exists()


@pytest.mark.parametrize("changed_file", ["prompts/helper.md", ".env"])
def test_pinned_rollback_retry_cannot_toggle_revisions(tmp_path: Path, changed_file: str) -> None:
    """The whole-tree guard rejects retry after rollback rotates YAML or environment revisions."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    first = install_config_bundle(source, target, process_env={})
    (source / changed_file).write_text("REVISION=rejected\n")
    second = install_config_bundle(source, target, process_env={})
    if changed_file == ".env":
        assert first.fingerprint == second.fingerprint
    assert first.digest != second.digest
    previous = tmp_path / "active.previous"
    install_config_bundle(previous, target, expected_digest=first.digest, process_env={})
    active_snapshot = _snapshot(target)
    previous_snapshot = _snapshot(previous)
    with pytest.raises(ValueError, match="digest"):
        install_config_bundle(previous, target, expected_digest=first.digest, process_env={})
    assert _snapshot(target) == active_snapshot
    assert _snapshot(previous) == previous_snapshot


@pytest.mark.parametrize("name", ["active", "active.previous", ".active.pending", ".active.retired"])
@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_recovery_paths_reject_files_and_symlinks(tmp_path: Path, name: str, kind: str) -> None:
    """Reserved siblings must never redirect recovery outside the managed directories."""
    source = _bundle(tmp_path / "source")
    outside = _bundle(tmp_path / "outside")
    before = _snapshot(outside)
    path = tmp_path / name
    if kind == "file":
        path.write_text("Keep")
    else:
        path.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="real directories"):
        install_config_bundle(source, tmp_path / "active", process_env={})
    assert _snapshot(outside) == before
    assert path.is_symlink() if kind == "symlink" else path.read_text() == "Keep"


@pytest.mark.parametrize("phase", ["retire", "retain"])
def test_rotation_rename_failure_recovers_without_losing_previous(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Post-publication rename errors retain the new active and recover rollback on retry."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Third prompt")
    rename = Path.rename
    failing_destination = tmp_path / (".active.retired" if phase == "retire" else "active.previous")

    def fail_rotation(path: Path, destination: Path) -> Path:
        if destination == failing_destination:
            msg = "rotation failed"
            raise OSError(msg)
        return rename(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", fail_rotation)
        receipt = install_config_bundle(source, target, process_env={})
        assert receipt.status == "installed"
        assert receipt.recovery_pending
    assert (target / "prompts/helper.md").read_text() == "Third prompt"
    assert (tmp_path / ".active.pending/prompts/helper.md").read_text() == "Second prompt"
    assert install_config_bundle(source, target, process_env={}).status == "unchanged"
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "Second prompt"


@pytest.mark.parametrize("name", [".active.pending", ".active.retired"])
def test_unowned_recovery_directories_are_untouched(tmp_path: Path, name: str) -> None:
    """An unrelated directory with a reserved name must never be adopted or removed."""
    source = _bundle(tmp_path / "source")
    recovery = _bundle(tmp_path / name)
    before = _snapshot(recovery)
    with pytest.raises(ValueError, match="recovery"):
        install_config_bundle(source, tmp_path / "active", process_env={})
    assert _snapshot(recovery) == before
    assert not (tmp_path / "active").exists()


def test_retired_cleanup_failure_keeps_success_receipt_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cleanup error after activation must not lose its receipt or block the next revision."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Third prompt")
    rmtree = shutil.rmtree

    def fail_cleanup(path: Path, **kwargs: object) -> None:
        if path.name == ".active.retired":
            msg = "cleanup failed"
            raise OSError(msg)
        rmtree(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", fail_cleanup)
        receipt = install_config_bundle(source, target, process_env={})
    assert receipt.status == "installed"
    assert receipt.recovery_pending
    assert (target / "prompts/helper.md").read_text() == "Third prompt"
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "Second prompt"
    assert install_config_bundle(source, target, process_env={}).status == "unchanged"
    assert not (tmp_path / ".active.retired").exists()
    (source / "prompts/helper.md").write_text("Fourth prompt")
    assert install_config_bundle(source, target, process_env={}).status == "installed"


@pytest.mark.parametrize("change", ["replace", "edit"])
def test_recovery_rejects_changed_owned_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    """A transaction cannot authorize mutation of changed recovery contents."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    rename = Path.rename

    def interrupt(path: Path, destination: Path) -> Path:
        if destination == target:
            raise SystemExit
        return rename(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(SystemExit):
            install_config_bundle(source, target, process_env={})
    pending = tmp_path / ".active.pending"
    if change == "replace":
        pending.rename(tmp_path / "saved")
        _bundle(pending, "Unrelated tree")
    else:
        (pending / ".env").write_text("RECOVERY_EDIT=keep\n")
    before = _snapshot(pending)
    with pytest.raises(ValueError, match="Unowned"):
        install_config_bundle(source, target, process_env={})
    assert _snapshot(pending) == before
    assert not target.exists()


@pytest.mark.parametrize("metadata", ["invalid", "[]", '{"digest": "wrong"}'])
def test_invalid_metadata_cannot_authorize_replacement(tmp_path: Path, metadata: str) -> None:
    """Corrupt drift baselines must fail closed without changing active files."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (target / ".mindroom-bundle.json").write_text(metadata)
    before = _snapshot(target)
    (source / "prompts/helper.md").write_text("Second prompt")
    with pytest.raises(ValueError, match="--force"):
        install_config_bundle(source, target, process_env={})
    assert _snapshot(target) == before


@pytest.mark.parametrize("suffix", ["lock", "transaction"])
def test_control_files_cannot_be_symlinks(tmp_path: Path, suffix: str) -> None:
    """Installer bookkeeping must not lock or overwrite files reached through links."""
    source = _bundle(tmp_path / "source")
    outside = tmp_path / "outside"
    outside.write_text("Keep")
    (tmp_path / f".active.{suffix}").symlink_to(outside)
    with pytest.raises(ValueError, match="real file"):
        install_config_bundle(source, tmp_path / "active", process_env={})
    assert outside.read_text() == "Keep"


@pytest.mark.parametrize("initialized", [False, True])
def test_unowned_previous_directory_cannot_be_rotated_or_deleted(tmp_path: Path, initialized: bool) -> None:
    """A preexisting or replaced previous tree is not owned merely because its path matches."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    if initialized:
        install_config_bundle(source, target, process_env={})
    previous = _bundle(tmp_path / "active.previous", "Keep unrelated files")
    before = _snapshot(previous)
    active = _snapshot(target)
    (source / "prompts/helper.md").write_text("New revision")
    with pytest.raises(ValueError, match="Unowned"):
        install_config_bundle(source, target, process_env={})
    assert _snapshot(previous) == before
    assert _snapshot(target) == active


def test_partial_transaction_write_preserves_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial journal write must not poison installer state before any tree moves."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    before = _snapshot(target)
    (source / "prompts/helper.md").write_text("Second prompt")

    def fail_dump(_value: object, stream: TextIO) -> None:
        assert len(list(tmp_path.glob(".active.transaction-*"))) == 1
        stream.write('{"pending":')
        msg = "journal write failed"
        raise OSError(msg)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", fail_dump)
        with pytest.raises(OSError, match="journal write failed"):
            install_config_bundle(source, target, process_env={})
    assert _snapshot(target) == before
    assert not list(tmp_path.glob(".active.transaction-*"))
    assert install_config_bundle(source, target, process_env={}).status == "installed"
    assert (tmp_path / ".active.transaction").read_text().endswith("\n")
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "First prompt"


def test_malformed_transaction_values_fail_closed(tmp_path: Path) -> None:
    """A record with valid keys but invalid digest types cannot authorize recovery."""
    source = _bundle(tmp_path / "source")
    journal = tmp_path / ".active.transaction"
    content = '{"pending": [], "retired": null}'
    journal.write_text(content)
    with pytest.raises(ValueError, match="Invalid bundle recovery"):
        install_config_bundle(source, tmp_path / "active", process_env={})
    assert journal.read_text() == content
    assert not (tmp_path / "active").exists()


def test_final_journal_write_failure_returns_success_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Completed tree rotation remains retryable when persisting idle ownership fails."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    dump = json.dump

    def fail_final_write(value: dict[str, object], stream: TextIO) -> None:
        if "previous" in value:
            stream.write('{"previous":')
            msg = "final journal write failed"
            raise OSError(msg)
        dump(value, stream)

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", fail_final_write)
        receipt = install_config_bundle(source, target, process_env={})
    assert receipt.status == "installed"
    assert receipt.recovery_pending
    assert (target / "prompts/helper.md").read_text() == "Second prompt"
    assert install_config_bundle(source, target, process_env={}).status == "unchanged"
    (source / "prompts/helper.md").write_text("Third prompt")
    assert install_config_bundle(source, target, process_env={}).status == "installed"
    assert (tmp_path / "active.previous/prompts/helper.md").read_text() == "Second prompt"


def test_copied_volume_preserves_bootstrap_and_installation(tmp_path: Path) -> None:
    """File-level restore keeps ownership even when every directory has a new inode or device."""
    source = _bundle(tmp_path / "source")
    volume = tmp_path / "volume"
    volume.mkdir()
    install_config_bundle(source, volume / "active", process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, volume / "active", process_env={})
    restored = tmp_path / "restored"
    shutil.copytree(volume, restored)
    target = restored / "active"
    assert install_config_bundle(source, target, initialize_only=True, process_env={}).status == "initialized"
    assert install_config_bundle(source, target, process_env={}).status == "unchanged"
    (source / "prompts/helper.md").write_text("Third prompt")
    assert install_config_bundle(source, target, process_env={}).status == "installed"
    assert (restored / "active.previous/prompts/helper.md").read_text() == "Second prompt"


@pytest.mark.parametrize("phase", ["publish", "rotate_previous"])
def test_copied_interrupted_volume_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Recovery recognizes complete saved trees after remount or file-level restore."""
    source = _bundle(tmp_path / "source")
    volume = tmp_path / "volume"
    volume.mkdir()
    target = volume / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Third prompt")
    rename = Path.rename
    interrupted_destination = target if phase == "publish" else volume / "active.previous"

    def interrupt(path: Path, destination: Path) -> Path:
        if destination == interrupted_destination:
            raise SystemExit
        return rename(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(SystemExit):
            install_config_bundle(source, target, process_env={})
    restored = tmp_path / "restored"
    shutil.copytree(volume, restored)
    install_config_bundle(source, restored / "active", process_env={})
    assert (restored / "active/prompts/helper.md").read_text() == "Third prompt"
    assert (restored / "active.previous/prompts/helper.md").read_text() == "Second prompt"


@pytest.mark.parametrize("change", ["edit", "replace", "symlink"])
def test_changed_previous_tree_is_never_deleted(tmp_path: Path, change: str) -> None:
    """Prior ownership must not authorize deleting a backup whose content changed."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    previous = tmp_path / "active.previous"
    if change == "replace":
        previous.rename(tmp_path / "saved")
        _bundle(previous, "Unrelated tree")
    elif change == "edit":
        (previous / ".env").write_text("BACKUP_EDIT=keep\n")
    else:
        (previous / ".mindroom-bundle.json").unlink()
        (previous / ".mindroom-bundle.json").symlink_to(source / "config.yaml")
    before = _snapshot(previous)
    active = _snapshot(target)
    (source / "prompts/helper.md").write_text("Third prompt")
    with pytest.raises(ValueError, match=r"Unowned|symlink"):
        install_config_bundle(source, target, process_env={})
    assert _snapshot(previous) == before
    assert _snapshot(target) == active


def test_recovery_digest_excludes_installer_metadata(tmp_path: Path) -> None:
    """Reserved regular metadata cannot change content identity or authorize authored content."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    install_config_bundle(source, target, process_env={})
    previous = tmp_path / "active.previous"
    (previous / ".mindroom-bundle.json").write_text("not a drift baseline")
    (source / "prompts/helper.md").write_text("Third prompt")
    assert install_config_bundle(source, target, process_env={}).status == "installed"
    assert (previous / "prompts/helper.md").read_text() == "Second prompt"


def test_forced_unmanaged_backup_needs_no_marker_mutation(tmp_path: Path) -> None:
    """Force preserves an unmanaged tree exactly and owns its backup through the external journal."""
    source = _bundle(tmp_path / "source", "Installed prompt")
    target = _bundle(tmp_path / "active", "Unmanaged prompt")
    before = _snapshot(target)
    install_config_bundle(source, target, force=True, process_env={})
    previous = tmp_path / "active.previous"
    assert _snapshot(previous) == before
    (source / "prompts/helper.md").write_text("Next prompt")
    assert install_config_bundle(source, target, process_env={}).status == "installed"
    assert (previous / "prompts/helper.md").read_text() == "Installed prompt"


def test_include_edits_and_their_new_or_removed_directories_are_sources(tmp_path: Path) -> None:
    """Every file the loader reads in either tree, and directories that only hold them, are sources."""
    old = _bundle(tmp_path / "old")
    new = shutil.copytree(old, tmp_path / "new")
    (new / "agents.yaml").write_text(
        "helper:\n  display_name: Helper\n  instructions:\n    - !include_text prompts/helper.md\n"
        "    - !include_text extra/more.md\n",
    )
    (new / "extra").mkdir()
    (new / "extra/more.md").write_text("More")
    (new / "prompts/helper.md").write_text("Second prompt")
    (new / ".mindroom-bundle.json").write_text("{}")
    sources = ("agents.yaml", "extra", "extra/more.md", "prompts/helper.md")
    assert classify_bundle_change(old, new, [Path("config.yaml")]) == _BundleChange(sources, ())
    assert classify_bundle_change(new, old, [Path("config.yaml")]) == _BundleChange(sources, ())


@pytest.mark.parametrize(
    ("change", "other"),
    [
        (".env", (".env",)),
        ("asset", ("plugins", "plugins/tool.py")),
        ("unreferenced_yaml", ("prompts/unused.yaml",)),
        ("include_dir_becomes_file", ("prompts",)),
        ("include_file_becomes_dir", ("prompts/helper.md",)),
    ],
)
def test_changes_outside_the_source_graph_are_reported(tmp_path: Path, change: str, other: tuple[str, ...]) -> None:
    """Environment, assets, unread files, and include paths that change type are never sources."""
    old = _bundle(tmp_path / "old")
    new = shutil.copytree(old, tmp_path / "new")
    if change == ".env":
        (new / ".env").write_text("MATRIX_SERVER_NAME=other.example.org\n")
    elif change == "asset":
        (new / "plugins").mkdir()
        (new / "plugins/tool.py").write_text("print('tool')\n")
    elif change == "unreferenced_yaml":
        (new / "prompts/unused.yaml").write_text("{}\n")
    else:
        (new / "agents.yaml").write_text("helper:\n  display_name: Helper\n")
        shutil.rmtree(new / "prompts")
        if change == "include_dir_becomes_file":
            (new / "prompts").write_text("#!/bin/sh\n")
            (new / "prompts").chmod(0o755)
        else:
            (new / "prompts/helper.md").mkdir(parents=True)
    change_set = classify_bundle_change(old, new, [Path("config.yaml")])
    assert change_set.other == other


def test_each_entrypoint_contributes_its_own_sources(tmp_path: Path) -> None:
    """Entrypoints in subdirectories cover only their own include graphs."""
    old = tmp_path / "old"
    for name in ("prod", "staging"):
        (old / "environments" / name).mkdir(parents=True)
        (old / "environments" / name / "config.yaml").write_text("agents: {}\n")
    (old / "scripts").mkdir()
    (old / "scripts/run.sh").write_text("true\n")
    new = shutil.copytree(old, tmp_path / "new")
    for name in ("prod", "staging"):
        (new / "environments" / name / "config.yaml").write_text(f"agents: {{}}\n# {name}\n")
    both = [Path("environments/prod/config.yaml"), Path("environments/staging/config.yaml")]
    assert classify_bundle_change(old, new, both).other == ()
    assert classify_bundle_change(old, new, both[:1]).other == ("environments/staging/config.yaml",)
    (new / "scripts/run.sh").write_text("false\n")
    assert classify_bundle_change(old, new, both).other == ("scripts/run.sh",)


@pytest.mark.parametrize("problem", ["missing_entrypoint", "missing_include", "symlink", "escaping_config"])
def test_unclassifiable_trees_fail_closed(tmp_path: Path, problem: str) -> None:
    """Classification needs both complete source graphs and the installer's tree rules."""
    old = _bundle(tmp_path / "old")
    new = shutil.copytree(old, tmp_path / "new")
    config = Path("config.yaml")
    if problem == "missing_entrypoint":
        (new / "config.yaml").unlink()
    elif problem == "missing_include":
        (new / "prompts/helper.md").unlink()
    elif problem == "symlink":
        (new / "link.md").symlink_to(new / "prompts/helper.md")
    else:
        config = Path("../config.yaml")
    with pytest.raises((*CONFIG_LOAD_USER_ERROR_TYPES, ValueError)):
        classify_bundle_change(old, new, [config])


def test_source_only_install_refuses_other_changes_before_publication(tmp_path: Path) -> None:
    """Source-only installation compares the staged candidate with the active tree under the lock."""
    source = _bundle(tmp_path / "source")
    target = tmp_path / "active"
    with pytest.raises(ValueError, match="existing target"):
        install_config_bundle(source, target, source_only=True, process_env={})
    assert not target.exists()
    install_config_bundle(source, target, process_env={})
    (source / "prompts/helper.md").write_text("Second prompt")
    (source / ".env").write_text("MATRIX_SERVER_NAME=other.example.org\n")
    active = _snapshot(target)
    with pytest.raises(ValueError, match=r"1 path\(s\) outside the YAML/include sources of config\.yaml: \.env;"):
        install_config_bundle(source, target, source_only=True, process_env={})
    assert _snapshot(target) == active
    assert not (tmp_path / "active.previous").exists()
    (source / ".env").write_text("MATRIX_SERVER_NAME=example.org\n")
    assert install_config_bundle(source, target, source_only=True, process_env={}).status == "installed"
    assert install_config_bundle(source, target, source_only=True, process_env={}).status == "unchanged"
    assert (target / "prompts/helper.md").read_text() == "Second prompt"

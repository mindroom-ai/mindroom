"""Browser extension registration inspection never opts a device in."""

from __future__ import annotations

import errno
import json
import os
import shutil
import stat
import sys
from contextlib import suppress
from pathlib import Path

import pytest

from mindroom.desktop.browser_extension_install import (
    _bundled_browser_extension_dir,
    _read_inspection_file,
    _sync_browser_extension_dir,
    inspect_browser_extension,
    install_browser_extension,
)


def test_inspection_detects_system_and_user_macos_apps_before_first_launch(tmp_path: Path) -> None:
    """Fresh application bundles are detected without seeding profile or host directories."""
    home = tmp_path / "home"
    applications = tmp_path / "Applications"
    (applications / "Google Chrome.app").mkdir(parents=True)
    (home / "Applications" / "Microsoft Edge.app").mkdir(parents=True)
    (home / "Applications" / "Brave Browser.app").mkdir()
    before = sorted(home.rglob("*"))

    status = inspect_browser_extension(home=home, platform="darwin", applications_dir=applications)

    assert status["installed_version"] is None
    assert status["id_matches"] is False
    assert status["extension_error"] is not None
    assert status["extension_error"]["code"] == "extension_missing"
    assert [(b["browser_name"], b["state"]) for b in status["browsers"]] == [
        ("Chrome", "missing"),
        ("Brave", "missing"),
        ("Edge", "missing"),
    ]
    assert status["browsers"][0]["manifest_path"] == status["browsers"][1]["manifest_path"]
    assert sorted(home.rglob("*")) == before


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX directory permissions")
def test_install_stages_update_from_read_only_bundle(tmp_path: Path) -> None:
    """A bundle in a read-only package can be staged without changing its permissions."""
    source = shutil.copytree(_bundled_browser_extension_dir(), tmp_path / "bundle")
    source.chmod(0o555)
    try:
        installed = install_browser_extension(home=tmp_path / "home", platform="linux", source_dir=source)
        assert (installed.extension_dir / "manifest.json").read_bytes() == (source / "manifest.json").read_bytes()
        assert installed.inspection["installed_version"] == installed.inspection["bundled_version"]
        assert installed.extension_dir.stat().st_mode & stat.S_IWUSR
        assert stat.S_IMODE(source.stat().st_mode) == 0o555
    finally:
        source.chmod(0o755)


def test_install_reports_partial_failure_and_read_only_inspection_checks_registration(tmp_path: Path) -> None:
    """A failed registration does not prevent other browsers from installing or being inspected."""
    chrome = tmp_path / ".config" / "google-chrome" / "NativeMessagingHosts"
    chrome.parent.mkdir(parents=True)
    (chrome.parent / "Local State").touch()
    chrome.touch()  # Prevent only Chrome's manifest from being written.
    (tmp_path / ".config" / "chromium").mkdir()
    (tmp_path / ".config" / "chromium" / "Local State").touch()

    installed = install_browser_extension(home=tmp_path, platform="linux")
    manifest = installed.extension_dir / "manifest.json"
    assert installed.inspection["id_matches"] is True
    assert installed.inspection["installed_version"] == installed.inspection["bundled_version"]
    chrome_status, chromium_status = installed.inspection["browsers"]
    assert chrome_status["state"] == "write_failed"
    assert chrome_status["error"] is not None
    assert chrome_status["error"]["code"] == "manifest_write_failed"
    assert chromium_status["state"] == "ready"
    assert [m.browser_name for m in installed.manifests] == ["Chromium"]

    payload = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps(payload | {"version": "0.0.1"}), encoding="utf-8")
    inspected = inspect_browser_extension(home=tmp_path, platform="linux")
    assert inspected["update_available"] is True
    assert inspected["installed_version"] == "0.0.1"

    manifest.write_text(json.dumps(payload | {"key": "b3RoZXI="}), encoding="utf-8")
    registration = Path(chromium_status["manifest_path"])
    wrong_origins = json.loads(registration.read_text(encoding="utf-8")) | {"allowed_origins": []}
    registration.write_text(json.dumps(wrong_origins), encoding="utf-8")
    inspected = inspect_browser_extension(home=tmp_path, platform="linux")
    assert inspected["id_matches"] is False
    assert inspected["extension_error"] is not None
    assert inspected["extension_error"]["code"] == "extension_id_mismatch"
    assert inspected["browsers"][1]["error"] == {
        "code": "invalid_registration",
        "message": "Unexpected name, type or origins.",
    }
    assert json.loads(registration.read_text(encoding="utf-8")) == wrong_origins
    assert chrome.is_file()


@pytest.mark.parametrize("custom_dir", [False, True])
def test_inspection_rejects_a_managed_launcher_with_missing_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    custom_dir: bool,
) -> None:
    """An executable wrapper cannot launch the host if the venv it names disappears."""
    (tmp_path / ".config" / "chromium").mkdir(parents=True)
    (tmp_path / ".config" / "chromium" / "Local State").touch()
    interpreter = tmp_path / "venv with 'quotes'" / "bin" / "python"
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to(sys.executable)
    monkeypatch.setattr(sys, "executable", str(interpreter))

    extension_dir = tmp_path / "custom" / "extension" if custom_dir else None
    installed = install_browser_extension(home=tmp_path, platform="linux", extension_dir=extension_dir)
    assert installed.inspection["browsers"][0]["state"] == "ready"
    interpreter.unlink()

    assert installed.host_executable.is_file()
    browser = inspect_browser_extension(home=tmp_path, platform="linux")["browsers"][0]
    assert browser["state"] == "invalid"
    assert browser["error"] is not None
    assert browser["error"]["code"] == "invalid_host"


def test_inspection_does_not_claim_readiness_for_custom_hosts(tmp_path: Path) -> None:
    """An executable custom host can be registered, but its launcher is not verified."""
    (tmp_path / ".config" / "chromium").mkdir(parents=True)
    (tmp_path / ".config" / "chromium" / "Local State").touch()
    custom = tmp_path / "custom-host"
    custom.symlink_to(sys.executable)
    installed = install_browser_extension(home=tmp_path, platform="linux", host_executable=custom)
    browser = inspect_browser_extension(home=tmp_path, platform="linux")["browsers"][0]
    assert browser == installed.inspection["browsers"][0]
    assert browser["state"] == "unverified"
    assert browser["error"] is None


@pytest.mark.skipif(os.name == "nt", reason="Opening a directory descriptor requires POSIX")
def test_inspection_closes_descriptor_when_manifest_is_a_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A non-file encountered during repeated inspection must not leak its descriptor."""
    fd = os.open(tmp_path, os.O_RDONLY)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, "open", lambda *_args, **_kwargs: fd)
            with pytest.raises((ValueError, IsADirectoryError)):
                _read_inspection_file(tmp_path)
        with pytest.raises(OSError, match=os.strerror(errno.EBADF)):
            os.fstat(fd)
    finally:
        with suppress(OSError):
            os.close(fd)


@pytest.mark.parametrize(
    "entry",
    [
        "unrelated-directory",
        "unrelated-file",
        "linked-manifest",
        pytest.param("[]", id="non-object"),
        pytest.param({"key": "YWJj"}, id="wrong-key"),
        pytest.param({"manifest_version": 2}, id="v2"),
        pytest.param({"manifest_version": 3.0}, id="float-mv3"),
        pytest.param({"manifest_version": None}, id="missing-manifest-version"),
        pytest.param({"name": None}, id="missing-name"),
        pytest.param({"name": ""}, id="empty-name"),
        pytest.param({"name": 1}, id="non-string-name"),
        pytest.param({"version": None}, id="missing-version"),
        pytest.param({"version": 1}, id="non-string-version"),
        pytest.param({"version": "1.bad"}, id="invalid-version"),
        pytest.param({"version": " 1.2 "}, id="version-whitespace"),
        pytest.param({"version": "1.02"}, id="leading-zero"),
        pytest.param({"version": "\uff11.2"}, id="non-ascii-version"),
        pytest.param({"version": "1.65536"}, id="version-out-of-range"),
        pytest.param({"version": "0.0"}, id="all-zero-version"),
        pytest.param({"version": "1.2.3.4.5"}, id="too-many-components"),
    ],
)
def test_install_refuses_unrelated_destinations(tmp_path: Path, entry: str | dict[str, object]) -> None:
    """Validation leaves unrelated entries and their directory identity untouched."""
    dest = tmp_path / "extension"
    if entry == "unrelated-file":
        sentinel = dest
    else:
        dest.mkdir()
        sentinel = dest / "keep"
        manifest = dest / "manifest.json"
        if isinstance(entry, dict):
            data = json.loads((_bundled_browser_extension_dir() / "manifest.json").read_bytes()) | entry
            manifest.write_text(json.dumps({key: value for key, value in data.items() if value is not None}))
        elif entry == "linked-manifest":
            manifest.symlink_to(_bundled_browser_extension_dir() / "manifest.json")
        elif entry != "unrelated-directory":
            manifest.write_text(entry)
    sentinel.write_text("keep me")
    before = {p: p.lstat().st_ino for p in tmp_path.rglob("*")}

    with pytest.raises(ValueError, match="Refusing to replace"):
        install_browser_extension(home=tmp_path, extension_dir=dest)

    assert {p: p.lstat().st_ino for p in tmp_path.rglob("*")} == before
    assert sentinel.read_text() == "keep me"


def test_install_accepts_empty_destination_and_valid_upgrade(tmp_path: Path) -> None:
    """An empty directory and a recognized MindRoom extension are both replaceable."""
    dest = tmp_path / "extension"
    dest.mkdir()
    _sync_browser_extension_dir(dest)
    manifest = dest / "manifest.json"
    bundled = manifest.read_bytes()
    manifest.write_text(json.dumps(json.loads(bundled) | {"version": "0.0.65535.0"}))
    (dest / "obsolete").touch()
    _sync_browser_extension_dir(dest)
    assert not (dest / "obsolete").exists()
    assert manifest.read_bytes() == bundled
    assert list(tmp_path.iterdir()) == [dest]


@pytest.mark.parametrize("dangling_symlink", [False, True])
def test_install_accepts_missing_destination_or_dangling_symlink(tmp_path: Path, *, dangling_symlink: bool) -> None:
    """A fresh install never writes into a final symlink's referent."""
    dest = tmp_path / "extension"
    if dangling_symlink:
        dest.symlink_to(tmp_path / "missing", target_is_directory=True)

    assert _sync_browser_extension_dir(dest) == dest
    assert not dest.is_symlink()
    assert (dest / "manifest.json").is_file()
    assert list(tmp_path.iterdir()) == [dest]


def test_install_does_not_delete_unrelated_directory_that_appears_during_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate the moved directory and preserve it when rollback is obstructed."""
    dest = tmp_path / "extension"
    copytree, rename = shutil.copytree, Path.rename

    def copy_with_racing_destination(src: Path, staging: Path) -> Path:
        with monkeypatch.context() as real:
            real.setattr(shutil, "copytree", copytree)
            result = copytree(src, staging)
        dest.mkdir()
        (dest / "unrelated").write_text("keep me")
        return result

    def move_with_obstruction(path: Path, target: Path) -> Path:
        result = rename(path, target)
        if path == dest:
            dest.mkdir()
            (dest / "winner").touch()
        return result

    monkeypatch.setattr(shutil, "copytree", copy_with_racing_destination)
    monkeypatch.setattr(Path, "rename", move_with_obstruction)
    with pytest.raises(ValueError, match="Refusing to replace"):
        _sync_browser_extension_dir(dest)

    assert not list(tmp_path.glob(".extension.staging-*"))
    [backup] = tmp_path.glob(".extension.backup-*")
    assert list(dest.iterdir()) == [dest / "winner"]
    assert (backup / "unrelated").read_text() == "keep me"

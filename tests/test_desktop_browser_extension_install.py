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
            patch.setattr(os, "open", lambda *_args: fd)
            with pytest.raises((ValueError, IsADirectoryError)):
                _read_inspection_file(tmp_path)
        with pytest.raises(OSError, match=os.strerror(errno.EBADF)):
            os.fstat(fd)
    finally:
        with suppress(OSError):
            os.close(fd)

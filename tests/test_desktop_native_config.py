"""Native desktop configuration contract tests."""

# ruff: noqa: D103

from __future__ import annotations

import json
import os
import re
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from mindroom.desktop.native_config import (
    NativeBrowserConfig,
    NativeCaptureConfig,
    NativeConfigError,
    NativeControllerEntry,
    NativeDesktopConfig,
    NativeFilesConfig,
    NativeShellConfig,
    load_native_config,
    native_config_path,
    save_native_config,
)
from mindroom.durable_write import write_json_file_durable
from mindroom.matrix.device_identity import PinnedMatrixDevice


def _payload(**updates: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "v": 1,
        "revision": 0,
        "enabled": True,
        "controller": {"user_id": "@controller:example.org", "device_id": "DEVICE", "ed25519": "key"},
        "allowed_requester_ids": ["@person:example.org"],
        "allowed_agent_names": ["assistant"],
        "allowed_app_ids": ["com.example.Editor"],
        "capture": {"max_screenshot_width": 1568, "jpeg_quality": 80},
        "browser": {
            "enabled": False,
            "executable_path": None,
            "user_data_dir": None,
            "timeout_seconds": 90,
        },
    }
    payload.update(updates)
    return payload


def test_native_config_round_trip_and_owner_only_mode(tmp_path: Path) -> None:
    path = native_config_path(tmp_path)
    saved = save_native_config(path, NativeDesktopConfig.from_payload(_payload()), expected_revision=0)
    assert saved.revision == 1
    assert load_native_config(path) == saved
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize("legacy_path", [None, "relative/path", "/existing/profile", {"unexpected": True}])
@pytest.mark.parametrize("version", [1, 2])
def test_legacy_browser_user_data_dir_is_ignored_on_load_and_edit(
    tmp_path: Path,
    legacy_path: object,
    version: int,
) -> None:
    """An old user-data setting does not authorize a launch, even after selecting profile mode."""
    path = native_config_path(tmp_path)
    path.parent.mkdir(mode=0o700)
    browser = {"enabled": True, "executable_path": None, "timeout_seconds": 90, "user_data_dir": legacy_path}
    payload = _payload(browser=browser) if version == 1 else _v2_payload([], enabled=False, browser=browser)
    path.write_text(json.dumps(payload), encoding="utf-8")
    path.chmod(0o600)

    loaded = load_native_config(path)
    edited = loaded.with_browser_config({"enabled": True, "mode": "profile", "user_data_dir": str(tmp_path)})
    assert edited.browser.profile_dir is None
    assert edited.browser.mode == "profile"
    saved = save_native_config(path, edited, expected_revision=0)
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["v"] == version
    assert written["browser"]["user_data_dir"] is None
    assert load_native_config(path) == saved


def _extended(roots: object, *, enabled: object = False, **updates: object) -> dict[str, object]:
    payload = _payload(**updates)
    payload["files"] = {"roots": roots}
    payload["shell"] = {"enabled": enabled}
    return payload


def test_old_config_loads_disabled_local_access_and_saves_complete_extended_payload(tmp_path: Path) -> None:
    path = native_config_path(tmp_path)
    path.parent.mkdir(mode=0o700)
    path.write_text(json.dumps(_payload(revision=4)), encoding="utf-8")
    path.chmod(0o600)
    old = load_native_config(path)
    assert old.files == NativeFilesConfig(roots=())
    assert old.shell == NativeShellConfig(enabled=False)
    saved = save_native_config(path, old, expected_revision=4)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        **_payload(revision=5),
        "files": {"roots": []},
        "shell": {"enabled": False},
    }
    assert load_native_config(path) == saved


@pytest.mark.parametrize(
    "app_id",
    [
        "chat.mindroom.control-hud",
        "chat.mindroom.update-hud",
        "CHAT.MINDROOM.CONTROL-HUD",
        "chat.mindroom.future-helper",
    ],
)
def test_native_config_rejects_reserved_bundle_ids(app_id: str) -> None:
    with pytest.raises(NativeConfigError, match="control MindRoom itself"):
        NativeDesktopConfig.from_payload(_payload(allowed_app_ids=["com.example.Editor", app_id]))


@pytest.mark.parametrize(
    ("app_ids", "message"),
    [
        (("chat.mindroom.control-hud",), "control MindRoom itself"),
        (("CHAT.MINDROOM.CONTROL-HUD",), "control MindRoom itself"),
        (("",), "non-empty text"),
        (("com.example.Editor", "com.example.Editor"), "must not contain duplicates"),
    ],
)
def test_native_config_constructor_validates_allowed_apps(app_ids: tuple[str, ...], message: str) -> None:
    with pytest.raises(NativeConfigError, match=message) as caught:
        NativeDesktopConfig(
            revision=0,
            enabled=False,
            allowed_app_ids=app_ids,
            capture=NativeCaptureConfig(),
            browser=NativeBrowserConfig(),
        )
    assert caught.value.code == "invalid_request"


def test_native_config_replace_rejects_reserved_bundle_ids() -> None:
    config = NativeDesktopConfig.from_payload(_payload())
    with pytest.raises(NativeConfigError, match="control MindRoom itself") as caught:
        replace(config, allowed_app_ids=("CHAT.MINDROOM.CONTROL-HUD",))
    assert caught.value.code == "invalid_request"


@pytest.mark.parametrize("existing", [False, True])
def test_save_rejects_reserved_bundle_ids_without_writing(tmp_path: Path, existing: bool) -> None:
    path = native_config_path(tmp_path)
    config = NativeDesktopConfig.from_payload(_payload())
    if existing:
        config = save_native_config(path, config, expected_revision=0)
    before = path.read_bytes() if existing else None

    # Simulate an invalid config that bypassed the frozen dataclass initializer.
    object.__setattr__(config, "allowed_app_ids", ("CHAT.MINDROOM.CONTROL-HUD",))
    with pytest.raises(NativeConfigError, match="control MindRoom itself") as caught:
        save_native_config(path, config, expected_revision=config.revision)
    assert caught.value.code == "invalid_request"
    assert path.parent.exists() is existing
    assert (path.read_bytes() if path.exists() else None) == before


def test_saved_config_that_allows_mindroom_itself_loads_and_saves_without_it(tmp_path: Path) -> None:
    """Earlier releases saved MindRoom's own app IDs; those setups must stay usable and editable, while edits refuse them."""
    path = native_config_path(tmp_path)
    path.parent.mkdir(mode=0o700)
    apps = [
        "chat.mindroom.menubar",
        "com.example.Editor",
        "chat.mindroom.desktophelper",
        "CHAT.MINDROOM.UPDATE-HUD",
        "chat.mindroom.future-helper",
    ]
    path.write_text(json.dumps(_payload(revision=3, allowed_app_ids=apps)), encoding="utf-8")
    path.chmod(0o600)
    loaded = load_native_config(path)
    assert loaded.allowed_app_ids == ("com.example.Editor",)
    save_native_config(path, loaded, expected_revision=3)
    assert json.loads(path.read_text(encoding="utf-8"))["allowed_app_ids"] == ["com.example.Editor"]
    with pytest.raises(NativeConfigError, match="control MindRoom itself"):
        loaded.with_allowed_apps(["com.example.Editor", "chat.mindroom.menubar"])


def test_extended_config_round_trips_without_checking_saved_root_availability(tmp_path: Path) -> None:
    missing = tmp_path / "removed-after-selection"
    config = NativeDesktopConfig.from_payload(_extended([str(tmp_path), str(missing)], enabled=True))
    assert config.files == NativeFilesConfig(roots=(tmp_path, missing))
    assert config.shell == NativeShellConfig(enabled=True)
    saved = save_native_config(native_config_path(tmp_path), config, expected_revision=0)
    assert saved.to_payload()["files"] == {"roots": [str(tmp_path), str(missing)]}
    assert saved.to_payload()["shell"] == {"enabled": True}
    assert load_native_config(native_config_path(tmp_path)) == saved


@pytest.mark.parametrize(
    "payload",
    [
        {**_payload(pairing_id="pair-a"), "files": {"roots": []}},
        {**_payload(pairing_id="pair-a"), "shell": {"enabled": False}},
        {**_extended([]), "files": {"roots": [], "writable": True}},
        {**_extended([]), "shell": {"enabled": False, "auto_approve_seconds": 60}},
        {**_extended([]), "files": []},
        _extended("/selected"),
        _extended(["/selected"] * 2),
        _extended([f"/selected/{index}" for index in range(33)]),
        _extended([7]),
        _extended([""]),
        _extended(["relative"]),
        _extended(["/selected/../other"]),
        _extended(["/selected\x00"]),
        _extended(["/" + "a" * 4096]),
        _extended([], enabled=1),
        _extended([], enabled=None),
    ],
)
def test_native_config_rejects_invalid_local_access(payload: dict[str, object]) -> None:
    with pytest.raises(NativeConfigError) as caught:
        NativeDesktopConfig.from_payload(payload)
    assert caught.value.code == "invalid_request"


def test_local_access_edit_canonicalizes_only_new_roots_and_preserves_other_settings(tmp_path: Path) -> None:
    saved_root = tmp_path / "saved"
    new_root = tmp_path / "new"
    new_root.mkdir()
    link = tmp_path / "link-to-new"
    link.symlink_to(new_root, target_is_directory=True)
    current = NativeDesktopConfig.from_payload(_extended([str(saved_root)], allowed_app_ids=[], pairing_id="pair-a"))

    updated = current.with_local_access({"roots": [str(saved_root), str(link)]}, {"enabled": True})

    assert updated.files.roots == (saved_root, new_root.resolve())
    assert updated.shell.enabled is True
    assert {**updated.to_payload(), "files": None, "shell": None} == {
        **current.to_payload(),
        "files": None,
        "shell": None,
    }


@pytest.mark.parametrize("new_root", ["missing", "file.txt", "duplicate-link"])
def test_local_access_edit_requires_new_unique_directories(tmp_path: Path, new_root: str) -> None:
    root = (tmp_path / "selected").resolve()
    root.mkdir()
    (tmp_path / "file.txt").write_text("not a folder", encoding="utf-8")
    (tmp_path / "duplicate-link").symlink_to(root, target_is_directory=True)
    current = NativeDesktopConfig.from_payload(_extended([str(root)]))
    with pytest.raises(NativeConfigError) as caught:
        current.with_local_access({"roots": [str(root), str(tmp_path / new_root)]}, {"enabled": False})
    assert caught.value.code == "invalid_request"


def test_native_config_compare_and_swap_rejects_stale_writer(tmp_path: Path) -> None:
    path = native_config_path(tmp_path)
    save_native_config(path, NativeDesktopConfig.from_payload(_payload()), expected_revision=0)
    with pytest.raises(NativeConfigError, match="changed") as caught:
        save_native_config(path, NativeDesktopConfig.from_payload(_payload()), expected_revision=0)
    assert caught.value.code == "revision_conflict"


def test_simultaneous_app_and_terminal_saves_have_one_winner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A concurrent edit cannot silently overwrite another writer with the same revision."""
    from mindroom.desktop import native_config  # noqa: PLC0415

    path = native_config_path(tmp_path)
    original_write = write_json_file_durable
    ready = threading.Barrier(2)

    def slow_write(*args: object, **kwargs: object) -> None:
        time.sleep(0.05)
        original_write(*args, **kwargs)

    monkeypatch.setattr(native_config, "write_json_file_durable", slow_write)

    def save(app: str) -> str:
        ready.wait(timeout=5)
        try:
            config = NativeDesktopConfig.from_payload(_payload(allowed_app_ids=[app]))
            save_native_config(path, config, expected_revision=0)
        except NativeConfigError as exc:
            return exc.code
        return app

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(save, ["com.example.First", "com.example.Second"]))
    assert results.count("revision_conflict") == 1
    assert load_native_config(path).allowed_app_ids == tuple(
        result for result in results if result != "revision_conflict"
    )


@pytest.mark.parametrize(
    "updates",
    [
        {"unknown": True},
        {"v": True},
        {"allowed_requester_ids": []},
        {"allowed_agent_names": ["same", "same"]},
        {"allowed_app_ids": [""]},
        {"allowed_app_ids": ["com.example.Editor", "chat.mindroom.menubar"]},
        {"allowed_app_ids": ["chat.mindroom.desktophelper"]},
        {"capture": {"max_screenshot_width": 319, "jpeg_quality": 80}},
        {"capture": {"max_screenshot_width": 1568, "jpeg_quality": 19}},
        {"capture": {"max_screenshot_width": 1568, "jpeg_quality": 96}},
        {
            "browser": {
                "enabled": True,
                "executable_path": "relative",
                "timeout_seconds": 90,
            },
        },
    ],
)
def test_native_config_rejects_invalid_payload(updates: dict[str, object]) -> None:
    with pytest.raises(NativeConfigError):
        NativeDesktopConfig.from_payload(_payload(**updates))


def test_load_native_config_rejects_permissive_mode(tmp_path: Path) -> None:
    path = native_config_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_payload()), encoding="utf-8")
    path.chmod(0o644)
    with pytest.raises(NativeConfigError, match="group or other"):
        load_native_config(path)


@pytest.mark.parametrize("operation", ["lstat", "open"])
def test_load_native_config_reports_filesystem_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    path = native_config_path(tmp_path)
    save_native_config(path, NativeDesktopConfig.from_payload(_payload()), expected_revision=0)

    def denied(*_args: object, **_kwargs: object) -> None:
        raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(Path if operation == "lstat" else os, operation, denied)
        with pytest.raises(NativeConfigError, match="could not be read") as caught:
            load_native_config(path)
    assert caught.value.code == "invalid_request"


@pytest.mark.parametrize("content", [b"{", b"\xff"])
def test_owned_malformed_config_can_be_repaired(tmp_path: Path, content: bytes) -> None:
    path = native_config_path(tmp_path)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    path.chmod(0o600)
    with pytest.raises(NativeConfigError) as caught:
        load_native_config(path)
    assert caught.value.code == "configuration_repair_required"
    assert caught.value.revision == 0
    saved = save_native_config(path, NativeDesktopConfig.from_payload(_payload()), expected_revision=0)
    assert load_native_config(path) == saved
    assert saved.revision == 1
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


@pytest.mark.parametrize(("mode", "writable"), [(0o644, False), (0o664, True), (0o646, True)])
def test_exposed_config_requires_owner_only_permissions_before_saving(
    tmp_path: Path,
    mode: int,
    writable: bool,
) -> None:
    path = native_config_path(tmp_path)
    path.parent.mkdir(parents=True)
    payload = _payload(revision=7)
    original = json.dumps(payload)
    path.write_text(original)
    path.chmod(mode)
    with pytest.raises(NativeConfigError) as caught:
        load_native_config(path)
    assert caught.value.code == "configuration_permissions"
    assert caught.value.revision == 7
    assert ("restore it from a trusted copy" in str(caught.value)) is writable
    config = NativeDesktopConfig.from_payload(payload)
    with pytest.raises(NativeConfigError, match="chmod 600"):
        save_native_config(path, config, expected_revision=7)
    assert path.read_text() == original
    assert stat.S_IMODE(path.stat().st_mode) == mode

    path.chmod(0o600)
    with pytest.raises(NativeConfigError, match="changed"):
        save_native_config(path, config, expected_revision=0)
    saved = save_native_config(path, config, expected_revision=7)
    assert saved.revision == 8
    assert load_native_config(path) == saved


@pytest.mark.parametrize("mode", [0o600, 0o644])
def test_semantically_invalid_config_cannot_be_repaired(tmp_path: Path, mode: int) -> None:
    path = native_config_path(tmp_path)
    path.parent.mkdir(parents=True)
    original = json.dumps(_payload(v=2))
    path.write_text(original)
    path.chmod(mode)
    with pytest.raises(NativeConfigError) as caught:
        save_native_config(path, NativeDesktopConfig.from_payload(_payload()), expected_revision=0)
    assert caught.value.code == "invalid_request"
    assert path.read_text() == original
    assert stat.S_IMODE(path.stat().st_mode) == mode


@pytest.mark.parametrize("kind", ["symlink", "directory", "foreign_owner", "unreadable"])
def test_unsupported_config_path_cannot_be_repaired(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    path = native_config_path(tmp_path)
    path.parent.mkdir(parents=True)
    target = tmp_path / "untouched.json"
    target.write_text("{")
    target.chmod(0o600)
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "directory":
        path.mkdir(mode=0o700)
    else:
        path.write_text("{")
        path.chmod(0o600)
    before = path.lstat()
    with monkeypatch.context() as patch:
        if kind == "foreign_owner":
            patch.setattr(os, "getuid", lambda: before.st_uid + 1)
        if kind == "unreadable":
            original_open = os.open

            def denied(file: Path, flags: int) -> int:
                if file == path:
                    raise PermissionError
                return original_open(file, flags)

            patch.setattr(os, "open", denied)
        with pytest.raises(NativeConfigError) as caught:
            save_native_config(path, NativeDesktopConfig.from_payload(_payload()), expected_revision=0)
    assert caught.value.code == "invalid_request"
    assert path.lstat() == before
    assert target.read_text() == "{"


def _v2_payload(controllers: list[dict[str, object]], **updates: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "v": 2,
        "revision": 0,
        "enabled": True,
        "controllers": controllers,
        "allowed_app_ids": ["com.example.Editor"],
        "capture": {"max_screenshot_width": 1568, "jpeg_quality": 80},
        "browser": {
            "enabled": False,
            "executable_path": None,
            "timeout_seconds": 90,
        },
    }
    payload.update(updates)
    return payload


def _controller_entry_payload(
    user_id: str = "@controller:example.org",
    device_id: str = "DEVICE",
    ed25519: str = "key",
    *,
    requesters: list[str] | None = None,
    agents: list[str] | None = None,
) -> dict[str, object]:
    return {
        "controller": {"user_id": user_id, "device_id": device_id, "ed25519": ed25519},
        "allowed_requester_ids": ["@person:example.org"] if requesters is None else requesters,
        "allowed_agent_names": ["assistant"] if agents is None else agents,
    }


@pytest.mark.parametrize("pairing_id", [None, "pair-a"])
def test_v1_payload_loads_into_single_controller_entry(tmp_path: Path, pairing_id: str | None) -> None:
    path = native_config_path(tmp_path)
    path.parent.mkdir(mode=0o700)
    fields = {} if pairing_id is None else {"pairing_id": pairing_id}
    path.write_text(json.dumps(_payload(revision=2) | fields), encoding="utf-8")
    path.chmod(0o600)

    loaded = load_native_config(path)
    expected_entry = NativeControllerEntry(
        controller=PinnedMatrixDevice("@controller:example.org", "DEVICE", "key"),
        allowed_requester_ids=("@person:example.org",),
        allowed_agent_names=("assistant",),
        pairing_id=pairing_id,
    )
    assert loaded.controllers == (expected_entry,)
    assert loaded.controller == expected_entry.controller
    assert loaded.controller_user_id == "@controller:example.org"
    assert loaded.controller_device_id == "DEVICE"
    assert loaded.allowed_requester_ids == expected_entry.allowed_requester_ids
    assert loaded.allowed_agent_names == expected_entry.allowed_agent_names
    payload = loaded.to_payload()
    assert payload["v"] == 1
    assert ("pairing_id" in payload) is (pairing_id is not None)
    assert NativeDesktopConfig.from_payload(payload) == loaded

    explicit_v2 = NativeDesktopConfig.from_payload(_v2_payload([_controller_entry_payload() | fields], revision=2))
    assert explicit_v2 == loaded
    assert explicit_v2.to_payload()["v"] == 1


@pytest.mark.parametrize("pairing_id", [None, "", " pad", "pad ", 123])
def test_rejects_invalid_pairing_ids(pairing_id: object) -> None:
    entry = _controller_entry_payload() | {"pairing_id": pairing_id}
    for payload in (_payload(pairing_id=pairing_id), _v2_payload([entry])):
        with pytest.raises(NativeConfigError, match="pairing_id"):
            NativeDesktopConfig.from_payload(payload)


def test_v2_roundtrip_and_upsert_remove_controller(tmp_path: Path) -> None:
    path = native_config_path(tmp_path)
    first = NativeControllerEntry(
        controller=PinnedMatrixDevice("@controller:example.org", "DEVICE", "key"),
        allowed_requester_ids=("@person:example.org",),
        allowed_agent_names=("assistant",),
    )
    second = NativeControllerEntry(
        controller=PinnedMatrixDevice("@other:example.org", "DEVICE_B", "key-b"),
        allowed_requester_ids=("@alice:example.org",),
        allowed_agent_names=("coder",),
    )

    cfg = NativeDesktopConfig.from_payload(_payload())
    multi = cfg.with_upserted_controller(second)
    second_id = multi.controllers[1].pairing_id
    assert second_id is not None
    assert re.fullmatch(r"[0-9a-f]{32}", second_id)
    second = replace(second, pairing_id=second_id)
    assert multi.controllers == (first, second)
    assert multi.with_allowed_apps([]).controllers == multi.controllers
    assert multi.controller == first.controller
    assert multi.allowed_requester_ids == first.allowed_requester_ids
    assert multi.allowed_agent_names == first.allowed_agent_names
    assert multi.to_payload()["v"] == 2
    assert "controller" not in multi.to_payload()
    assert "pairing_id" not in multi.to_payload()["controllers"][0]
    assert multi.to_payload()["controllers"][1]["pairing_id"] == second_id

    saved = save_native_config(path, multi, expected_revision=0)
    assert json.loads(path.read_text(encoding="utf-8"))["v"] == 2
    assert load_native_config(path) == saved

    updated_first = NativeControllerEntry(
        controller=first.controller,
        allowed_requester_ids=("@person:example.org", "@bob:example.org"),
        allowed_agent_names=("assistant", "reviewer"),
    )
    upserted = saved.with_upserted_controller(updated_first)
    first_id = upserted.controllers[0].pairing_id
    assert first_id not in {None, second_id}
    assert upserted.controllers == (replace(updated_first, pairing_id=first_id), second)
    reupserted = upserted.with_upserted_controller(updated_first)
    assert reupserted.controllers[0].pairing_id not in {None, first_id, second_id}
    assert reupserted.controllers[1] == second

    one_left = upserted.with_removed_controller(first.controller)
    assert one_left.enabled is True
    assert one_left.controllers == (second,)
    assert one_left.controller == second.controller
    assert one_left.to_payload()["v"] == 1
    assert one_left.to_payload()["pairing_id"] == second_id

    empty = one_left.with_removed_controller(second.controller)
    assert empty.enabled is False
    assert empty.controllers == ()
    assert empty.allowed_requester_ids == ()
    assert empty.allowed_agent_names == ()
    assert empty.to_payload()["v"] == 2
    assert empty.to_payload()["controllers"] == []
    with pytest.raises(NativeConfigError) as missing_controller:
        _ = empty.controller
    assert missing_controller.value.code == "configuration_missing"

    saved_empty = save_native_config(path, empty, expected_revision=1)
    assert load_native_config(path) == saved_empty

    with pytest.raises(NativeConfigError) as unknown_remove:
        saved.with_removed_controller(PinnedMatrixDevice("@unknown:example.org", "DEVICE", "key"))
    assert unknown_remove.value.code == "invalid_request"


@pytest.mark.parametrize(
    "payload",
    [
        _v2_payload([_controller_entry_payload(), _controller_entry_payload()]),
        _v2_payload([_controller_entry_payload(), _controller_entry_payload(ed25519="different-key")]),
        _v2_payload([], enabled=True),
        _v2_payload([_controller_entry_payload()], v=3),
        _v2_payload([_controller_entry_payload()], unknown=True),
        _v2_payload([_controller_entry_payload()], controller={"user_id": "@a:b", "device_id": "D", "ed25519": "k"}),
        _v2_payload([{**_controller_entry_payload(), "extra": True}]),
        _v2_payload([_controller_entry_payload(requesters=[])]),
        _v2_payload([_controller_entry_payload(agents=["dup", "dup"])]),
        _v2_payload([_controller_entry_payload()], files={"roots": []}),
    ],
)
def test_v2_rejects_invalid_and_duplicate_controller_payloads(payload: dict[str, object]) -> None:
    with pytest.raises(NativeConfigError) as caught:
        NativeDesktopConfig.from_payload(payload)
    assert caught.value.code == "invalid_request"


def test_upsert_rejects_mismatched_ed25519_for_same_device() -> None:
    cfg = NativeDesktopConfig.from_payload(_payload())
    conflicting = NativeControllerEntry(
        controller=PinnedMatrixDevice("@controller:example.org", "DEVICE", "other-key"),
        allowed_requester_ids=("@person:example.org",),
        allowed_agent_names=("assistant",),
    )
    with pytest.raises(NativeConfigError) as caught:
        cfg.with_upserted_controller(conflicting)
    assert caught.value.code == "invalid_request"


def test_native_config_accepts_full_jpeg_quality_range() -> None:
    """Saved configs accept jpeg_quality from 20 through 95."""
    for quality in (20, 35, 95):
        cfg = NativeDesktopConfig.from_payload(
            _payload(capture={"max_screenshot_width": 1568, "jpeg_quality": quality}),
        )
        assert cfg.capture.jpeg_quality == quality


def test_browser_modes_profile_and_cdp_round_trip(tmp_path: Path) -> None:
    profile_dir = tmp_path / "managed-profile"
    profile_cfg = NativeDesktopConfig.from_payload(
        _payload(
            browser={
                "enabled": True,
                "executable_path": None,
                "timeout_seconds": 60,
                "mode": "profile",
                "profile_dir": str(profile_dir),
                "allow_private_networks": True,
            },
        ),
    )
    assert profile_cfg.browser.mode == "profile"
    assert profile_cfg.browser.profile_dir == profile_dir
    assert profile_cfg.browser.allow_private_networks is True
    path = native_config_path(tmp_path)
    saved_profile = save_native_config(path, profile_cfg, expected_revision=0)
    assert load_native_config(path) == saved_profile

    cdp_cfg = NativeDesktopConfig.from_payload(
        _payload(
            revision=saved_profile.revision,
            browser={
                "enabled": True,
                "executable_path": None,
                "timeout_seconds": 90,
                "mode": "cdp",
                "cdp_url": "http://127.0.0.1:9222",
            },
        ),
    )
    assert cdp_cfg.browser.mode == "cdp"
    assert cdp_cfg.browser.cdp_url == "http://127.0.0.1:9222"
    saved_cdp = save_native_config(path, cdp_cfg, expected_revision=saved_profile.revision)
    assert load_native_config(path) == saved_cdp


@pytest.mark.parametrize(
    "browser_updates",
    [
        {"mode": "invalid"},
        {"enabled": True, "mode": "cdp", "cdp_url": None},
        {"enabled": True, "mode": "cdp", "cdp_url": "http://example.com:9222"},
        {"enabled": True, "mode": "cdp", "cdp_url": "http://user:pass@127.0.0.1:9222"},
        {"enabled": True, "mode": "cdp", "cdp_url": "ftp://127.0.0.1:9222"},
        {"mode": "profile", "profile_dir": "relative/profile"},
        {"mode": "profile", "profile_dir": "/selected/a/../b"},
        {"allow_private_networks": "yes"},
        {"allow_loopback": "yes"},
        {"allow_loopback": 1},
    ],
)
def test_browser_mode_validation_rejects_invalid_settings(browser_updates: dict[str, object]) -> None:
    base_browser = {
        "enabled": False,
        "executable_path": None,
        "timeout_seconds": 90,
        **browser_updates,
    }
    with pytest.raises(NativeConfigError) as caught:
        NativeDesktopConfig.from_payload(_payload(browser=base_browser))
    assert caught.value.code == "invalid_request"


def test_browser_profile_dir_rejects_existing_regular_file(tmp_path: Path) -> None:
    regular_file = tmp_path / "not-a-dir"
    regular_file.write_text("file", encoding="utf-8")
    with pytest.raises(NativeConfigError, match="profile_dir must be a directory") as caught:
        NativeDesktopConfig.from_payload(
            _payload(
                browser={
                    "enabled": True,
                    "executable_path": None,
                    "timeout_seconds": 90,
                    "mode": "profile",
                    "profile_dir": str(regular_file),
                },
            ),
        )
    assert caught.value.code == "invalid_request"


def test_browser_allow_loopback_defaults_false_and_round_trips(tmp_path: Path) -> None:
    default_cfg = NativeDesktopConfig.from_payload(_payload())
    assert default_cfg.browser.allow_loopback is False
    assert default_cfg.browser.allow_private_networks is False
    assert "allow_loopback" not in default_cfg.to_payload()["browser"]

    loopback_cfg = NativeDesktopConfig.from_payload(
        _payload(
            browser={
                "enabled": True,
                "executable_path": None,
                "timeout_seconds": 60,
                "mode": "profile",
                "allow_loopback": True,
            },
        ),
    )
    assert loopback_cfg.browser.allow_loopback is True
    assert loopback_cfg.browser.allow_private_networks is False
    assert loopback_cfg.to_payload()["browser"]["allow_loopback"] is True
    assert "allow_private_networks" not in loopback_cfg.to_payload()["browser"]

    path = native_config_path(tmp_path)
    saved = save_native_config(path, loopback_cfg, expected_revision=0)
    reloaded = load_native_config(path)
    assert reloaded == saved
    assert reloaded.browser.allow_loopback is True
    assert reloaded.browser.allow_private_networks is False

    with pytest.raises(NativeConfigError) as bad_direct:
        NativeBrowserConfig(allow_loopback="yes")  # type: ignore[arg-type]
    assert bad_direct.value.code == "invalid_request"
    assert str(bad_direct.value) == "Native desktop browser allow_loopback must be a boolean."

    with pytest.raises(NativeConfigError) as bad_payload:
        NativeDesktopConfig.from_payload(
            _payload(
                browser={
                    "enabled": False,
                    "executable_path": None,
                    "timeout_seconds": 90,
                    "allow_loopback": "yes",
                },
            ),
        )
    assert bad_payload.value.code == "invalid_request"
    assert str(bad_payload.value) == "Native desktop browser allow_loopback must be a boolean."

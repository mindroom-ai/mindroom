"""Tests for layout-aware macOS virtual keycode resolution via Carbon HIToolbox."""

from __future__ import annotations

import asyncio
import ctypes
import string
import sys
from dataclasses import dataclass, field
from threading import current_thread, main_thread
from types import SimpleNamespace

import pytest

from mindroom.desktop import macos_input, macos_keycodes
from mindroom.desktop.accessibility import InputDestination
from mindroom.desktop.gui_actions import execute_fallback_control
from tests.desktop_helpers import APP_ID, FakeProvider, _command


@pytest.fixture(autouse=True)
def _reset_keycodes_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(macos_keycodes, "_libs", {})
    monkeypatch.setattr(macos_keycodes, "_symbols", {})
    monkeypatch.setattr(macos_keycodes, "_constants", {})
    monkeypatch.setattr(macos_keycodes, "_layout_cache", {})


def _install_fake_libs(monkeypatch: pytest.MonkeyPatch, libs: dict[str, object]) -> None:
    def fake_load(path: str) -> object:
        return libs.get(path)

    monkeypatch.setattr(macos_keycodes, "_load_library", fake_load)


@dataclass
class _FakeCarbonLayout:
    buf: ctypes.Array[ctypes.c_char]
    length: int
    keycode_to_chars: dict[int, str]
    kbd_type: int = 40
    source_ptr: int = 0x1000
    data_ptr_ref: int = 0x2000
    prop_key: int = 0x3000
    status_by_keycode: dict[int, int] = field(default_factory=dict)
    command_keycode_to_chars: dict[int, str] = field(default_factory=dict)
    translate_calls: int = 0
    released: list[int | None] = field(default_factory=list)
    get_prop_args: list[tuple[int | None, int | None]] = field(default_factory=list)

    def set_layout(
        self,
        new_bytes: bytes,
        new_map: dict[int, str],
        *,
        new_kbd_type: int | None = None,
    ) -> None:
        self.buf = ctypes.create_string_buffer(new_bytes)
        self.length = len(new_bytes)
        self.keycode_to_chars = dict(new_map)
        if new_kbd_type is not None:
            self.kbd_type = new_kbd_type

    def copy_source(self) -> int:
        return self.source_ptr

    def get_property(self, src: ctypes.c_void_p, key: ctypes.c_void_p) -> int:
        self.get_prop_args.append((src.value, key.value))
        return self.data_ptr_ref

    def get_kbd_type(self) -> int:
        return self.kbd_type

    def get_byte_ptr(self, data: ctypes.c_void_p) -> int:
        return ctypes.addressof(self.buf) if data.value == self.data_ptr_ref else 0

    def get_length(self, data: ctypes.c_void_p) -> int:
        return self.length if data.value == self.data_ptr_ref else 0

    def cf_release(self, ptr: ctypes.c_void_p) -> None:
        self.released.append(ptr.value)

    def uc_key_translate(
        self,
        layout_ptr: ctypes.c_void_p,
        keycode: ctypes.c_uint16,
        action: ctypes.c_uint16,
        modifiers: ctypes.c_uint32,
        kbd: ctypes.c_uint32,
        options: ctypes.c_uint32,
        dead_key_state: object,
        max_len: ctypes.c_ulong,
        actual_len_ptr: object,
        chars_buf: object,
    ) -> int:
        assert layout_ptr.value == ctypes.addressof(self.buf)
        assert action.value == 0
        assert modifiers.value in {0, 1}
        assert kbd.value == self.kbd_type
        assert options.value == 1
        assert ctypes.cast(dead_key_state, ctypes.POINTER(ctypes.c_uint32))[0] == 0
        assert max_len.value >= 1
        self.translate_calls += 1

        status = self.status_by_keycode.get(keycode.value, 0)
        if status != 0:
            return status

        layout = self.command_keycode_to_chars if modifiers.value == 1 else self.keycode_to_chars
        text = layout.get(keycode.value, "")
        actual_out = ctypes.cast(actual_len_ptr, ctypes.POINTER(ctypes.c_ulong))
        chars_out = ctypes.cast(chars_buf, ctypes.POINTER(ctypes.c_uint16))
        actual_out[0] = len(text)
        for index, ch in enumerate(text[: max_len.value]):
            chars_out[index] = ord(ch)
        return 0


def _install_fake_carbon_layout(
    monkeypatch: pytest.MonkeyPatch,
    *,
    layout_bytes: bytes,
    keycode_to_chars: dict[int, str],
    kbd_type: int = 40,
    source_ptr: int = 0x1000,
    data_ptr_ref: int = 0x2000,
    prop_key: int = 0x3000,
    status_by_keycode: dict[int, int] | None = None,
) -> _FakeCarbonLayout:
    """Install fake HIToolbox and CoreFoundation libraries backed by a mutable layout state."""
    fake = _FakeCarbonLayout(
        buf=ctypes.create_string_buffer(layout_bytes),
        length=len(layout_bytes),
        keycode_to_chars=dict(keycode_to_chars),
        kbd_type=kbd_type,
        source_ptr=source_ptr,
        data_ptr_ref=data_ptr_ref,
        prop_key=prop_key,
        status_by_keycode=dict(status_by_keycode or {}),
    )
    monkeypatch.setattr(macos_keycodes, "_const_ptr", lambda _name: prop_key)
    _install_fake_libs(
        monkeypatch,
        {
            macos_keycodes._HITOOLBOX: SimpleNamespace(
                TISCopyCurrentKeyboardLayoutInputSource=fake.copy_source,
                TISGetInputSourceProperty=fake.get_property,
                LMGetKbdType=fake.get_kbd_type,
                UCKeyTranslate=fake.uc_key_translate,
            ),
            macos_keycodes._CF: SimpleNamespace(
                CFDataGetBytePtr=fake.get_byte_ptr,
                CFDataGetLength=fake.get_length,
                CFRelease=fake.cf_release,
            ),
        },
    )
    return fake


def test_us_qwerty_table_contains_all_letters_and_fixed_keys() -> None:
    """The US fallback covers all lowercase ASCII letters, and navigation/control keys are fixed."""
    for letter in string.ascii_lowercase:
        assert letter in macos_keycodes._US_QWERTY_LETTER_KEYCODES
        assert 0 <= macos_keycodes._US_QWERTY_LETTER_KEYCODES[letter] < 128

    expected_fixed = {
        "return": 36,
        "enter": 36,
        "tab": 48,
        "space": 49,
        "backspace": 51,
        "escape": 53,
        "esc": 53,
        "home": 115,
        "pageup": 116,
        "delete": 117,
        "end": 119,
        "pagedown": 121,
        "left": 123,
        "right": 124,
        "down": 125,
        "up": 126,
    }
    for key, expected in expected_fixed.items():
        assert macos_keycodes.resolve_macos_keycode(key) == expected


def test_fixed_keys_never_invoke_carbon_scanning(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixed non-layout keys resolve directly without loading or querying Carbon."""
    monkeypatch.setattr(sys, "platform", "darwin")
    loaded: list[str] = []

    def fail_if_loaded(path: str) -> object:
        loaded.append(path)
        msg = f"Unexpected Carbon load for fixed key: {path}"
        raise AssertionError(msg)

    monkeypatch.setattr(macos_keycodes, "_load_library", fail_if_loaded)

    for key, expected in macos_keycodes._FIXED_KEYCODES.items():
        assert macos_keycodes.resolve_macos_keycode(key) == expected
    assert macos_keycodes.resolve_macos_keycode("unknown") is None
    assert loaded == []


def test_non_darwin_falls_back_to_us_qwerty_without_carbon(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-macOS platforms return _US_QWERTY_LETTER_KEYCODES without touching Carbon."""
    monkeypatch.setattr(sys, "platform", "linux")
    loaded: list[str] = []
    monkeypatch.setattr(macos_keycodes, "_load_library", lambda path: loaded.append(path))

    for key, expected in macos_keycodes._US_QWERTY_LETTER_KEYCODES.items():
        assert macos_keycodes.resolve_macos_keycode(key) == expected
    assert macos_keycodes.resolve_macos_keycode("F1") is None
    assert loaded == []


def test_fail_soft_when_libraries_absent_or_return_null(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unavailable libraries or NULL Carbon pointers fall back to US QWERTY and preserve CFRelease hygiene."""
    monkeypatch.setattr(sys, "platform", "darwin")

    # No Carbon/CoreFoundation libraries available.
    _install_fake_libs(monkeypatch, {})
    assert macos_keycodes.resolve_macos_keycode("a") == 0
    assert macos_keycodes.resolve_macos_keycode("z") == 6

    # TISCopyCurrentKeyboardLayoutInputSource returns NULL -> no CFRelease.
    monkeypatch.setattr(macos_keycodes, "_symbols", {})
    monkeypatch.setattr(macos_keycodes, "_constants", {})
    fake = _install_fake_carbon_layout(
        monkeypatch,
        layout_bytes=b"azerty",
        keycode_to_chars={12: "a"},
        source_ptr=0,
    )
    assert macos_keycodes.resolve_macos_keycode("a") == 0
    assert fake.released == []

    # TISGetInputSourceProperty returns NULL -> CFRelease still called on input source.
    fake.source_ptr = 0x1111
    fake.data_ptr_ref = 0
    assert macos_keycodes.resolve_macos_keycode("a") == 0
    assert fake.released == [0x1111]

    # Zero-length CFData -> falls back cleanly and releases input source (not CFData).
    fake.released.clear()
    fake.data_ptr_ref = 0x2222
    fake.length = 0
    assert macos_keycodes.resolve_macos_keycode("a") == 0
    assert fake.released == [0x1111]


def test_custom_azerty_layout_caching_refresh_and_cfrelease(monkeypatch: pytest.MonkeyPatch) -> None:
    """Layout scanning maps AZERTY letters accurately, caches by (layout_bytes, kbd_type), and releases input source."""
    monkeypatch.setattr(sys, "platform", "darwin")
    azerty = {
        12: "a",
        0: "q",
        13: "z",
        6: "w",
        41: "m",
        # Duplicate 'a' at higher keycode must not overwrite the first match (12).
        99: "a",
        # Multi-character dead-key expansion and uppercase letters must be ignored.
        50: "ab",
        51: "A",
    }
    fake = _install_fake_carbon_layout(
        monkeypatch,
        layout_bytes=b"french-azerty-v1",
        keycode_to_chars=azerty,
        source_ptr=0x4000,
        data_ptr_ref=0x5000,
        prop_key=0x6000,
        status_by_keycode={20: -50},
    )

    assert macos_keycodes.resolve_macos_keycode("a") == 12
    assert fake.translate_calls == 128
    assert fake.get_prop_args == [(0x4000, 0x6000)]
    assert fake.released == [0x4000]

    # Repeated lookups with identical layout bytes hit the cache without re-scanning.
    assert macos_keycodes.resolve_macos_keycode("q") == 0
    assert macos_keycodes.resolve_macos_keycode("z") == 13
    assert macos_keycodes.resolve_macos_keycode("w") == 6
    assert macos_keycodes.resolve_macos_keycode("m") == 41
    assert fake.translate_calls == 128
    # Input source is released on every call; CFDataRef (0x5000) is never released.
    assert fake.released == [0x4000] * 5

    # Switching layout bytes triggers a fresh scan and resolves the new layout.
    fake.set_layout(b"german-qwertz-v1", {0: "a", 16: "z", 6: "y"})
    assert macos_keycodes.resolve_macos_keycode("z") == 16
    assert macos_keycodes.resolve_macos_keycode("y") == 6
    assert fake.translate_calls == 256
    assert fake.released == [0x4000] * 7


def test_non_latin_layout_falls_back_to_us_qwerty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Non-Latin layouts without ASCII letter mappings fall back cleanly to US QWERTY."""
    monkeypatch.setattr(sys, "platform", "darwin")
    cyrillic = {0: "\u0444", 1: "\u044b", 6: "\u044f", 8: "\u0441", 9: "\u043c", 12: "\u0439"}
    fake = _install_fake_carbon_layout(
        monkeypatch,
        layout_bytes=b"russian-layout-v1",
        keycode_to_chars=cyrillic,
        source_ptr=0x7000,
        data_ptr_ref=0x8000,
    )

    assert macos_keycodes.resolve_macos_keycode("a") == macos_keycodes._US_QWERTY_LETTER_KEYCODES["a"]
    assert macos_keycodes.resolve_macos_keycode("c") == macos_keycodes._US_QWERTY_LETTER_KEYCODES["c"]
    assert macos_keycodes.resolve_macos_keycode("z") == macos_keycodes._US_QWERTY_LETTER_KEYCODES["z"]
    assert fake.translate_calls == 128
    assert fake.released == [0x7000] * 3


def test_dvorak_qwerty_command_uses_separate_modifier_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same layout bytes and keyboard type map shortcuts differently from plain keys."""
    monkeypatch.setattr(sys, "platform", "darwin")
    fake = _install_fake_carbon_layout(
        monkeypatch,
        layout_bytes=b"Dvorak - QWERTY Command",
        keycode_to_chars={9: "k", 34: "c", 47: "v"},
    )
    fake.command_keycode_to_chars = {40: "k", 8: "c", 9: "v"}
    assert macos_keycodes.resolve_macos_keycode("k") == 9
    assert macos_keycodes.resolve_macos_keycode("k", command=True) == 40
    assert macos_keycodes.resolve_macos_keycode("c", command=True) == 8
    assert macos_keycodes.resolve_macos_keycode("v", command=True) == 9
    assert macos_keycodes.resolve_macos_keycode("c") == 34
    assert macos_keycodes.resolve_macos_keycode("v") == 47
    assert macos_keycodes.resolve_macos_keycode("z", command=True) == 6  # Unmapped: US fallback.
    assert fake.translate_calls == 256


@pytest.mark.asyncio
async def test_async_letter_actions_resolve_before_entering_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send only the requested keycode to the worker; Carbon stays on main and the scope expires."""
    monkeypatch.setattr(macos_keycodes, "sys", SimpleNamespace(platform="darwin"))
    fake = _install_fake_carbon_layout(monkeypatch, layout_bytes=b"dispatch-layout-1", keycode_to_chars={16: "a"})
    fake.command_keycode_to_chars = {28: "k", 0: "v"}
    symbols = macos_keycodes._syms

    def main_thread_symbols(*names: str) -> tuple[object, ...] | None:
        assert current_thread() is main_thread(), "Carbon lookup on a worker"
        return symbols(*names)

    monkeypatch.setattr(macos_keycodes, "_syms", main_thread_symbols)
    posted = []

    def post_key(_pid: int, keycode: int, **_kwargs: object) -> None:
        assert current_thread() is not main_thread()
        posted.append(keycode)

    monkeypatch.setattr(macos_input, "_post_pid_key", post_key)
    provider = FakeProvider()
    monkeypatch.setattr(provider, "keypress", lambda *, keys, **_kw: macos_input.keypress_background(42, 7, keys))
    monkeypatch.setattr(provider, "paste", lambda **_kw: macos_input.keypress_background(42, 7, ("command", "v")))
    destination = InputDestination(APP_ID, "state-1")

    async def dispatch(action: str, **params: object) -> None:
        command = _command(action, parameters={"app": APP_ID, "state_id": "state-1", **params})
        await execute_fallback_control(provider, command, destination=destination)

    await dispatch("keypress", keys=[" Cmd ", " K "])
    await dispatch("keypress", keys=["ctrl", "a"])
    await dispatch("keypress", keys=["return"])
    await dispatch("paste", text="payload", format="html")
    fake.set_layout(b"dispatch-layout-2", {16: "a"})
    fake.command_keycode_to_chars = {11: "v"}
    await dispatch("paste", text="payload", format="text")
    assert posted == [28, 16, 36, 0, 11]
    assert len(fake.released) == 4  # Fixed Return doesn't ask Carbon for a layout.
    assert await asyncio.to_thread(macos_keycodes.resolve_macos_keycode, "v", command=True) == 9


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS-only live Carbon HIToolbox smoke test")
@pytest.mark.parametrize("command", [False, True])
def test_live_macos_keycode_lookup_smoke(monkeypatch: pytest.MonkeyPatch, *, command: bool) -> None:
    """Read the active layout through Carbon; non-Latin layouts need not map any ASCII letters."""
    layout = macos_keycodes._current_layout_letters(command=command)
    assert layout is not None
    monkeypatch.setattr(macos_keycodes, "_US_QWERTY_LETTER_KEYCODES", {})
    for key, code in layout.items():
        assert 0 <= code <= 127
        assert macos_keycodes.resolve_macos_keycode(key, command=command) == code
    assert macos_keycodes.resolve_macos_keycode("return") == 36
    assert macos_keycodes.resolve_macos_keycode("not-a-key") is None

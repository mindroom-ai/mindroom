# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir bundle for the fixed-identity desktop helper."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
hiddenimports = (
    collect_submodules("mindroom.browser")
    + collect_submodules("mindroom.desktop")
    + collect_submodules("mindroom.matrix")
)
datas = copy_metadata("mindroom") + [
    (str(root / "src/mindroom/desktop/browser_extension"), "browser-extension"),
]
binaries = []
for package in ("aiohttp", "mcp", "httpx2", "httpcore2", "nio", "olm", "playwright", "pyautogui", "PIL"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

analysis = Analysis(
    [str(root / "src/mindroom/desktop/native_entry.py")],
    pathex=[str(root / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + ["ApplicationServices", "Cocoa", "Quartz", "ScreenCaptureKit"],
    excludes=["tkinter"],
    noarchive=False,
)
pyz = PYZ(analysis.pure)
executable = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="MindRoom Desktop Helper",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    target_arch="arm64",
)
collected = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="MindRoom Desktop Helper",
)
app = BUNDLE(
    collected,
    name="MindRoom Desktop Helper.app",
    icon=None,
    bundle_identifier="chat.mindroom.desktophelper",
    info_plist={
        "CFBundleDisplayName": "MindRoom Desktop Helper",
        "CFBundleName": "MindRoom Desktop Helper",
        "CFBundleVersion": "1",
        "LSBackgroundOnly": True,
        "LSMinimumSystemVersion": "14.0",
        "NSAppleEventsUsageDescription": "MindRoom controls only the applications you explicitly allow.",
    },
)

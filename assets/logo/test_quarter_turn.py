# ruff: noqa: INP001 -- Standalone logo script modules, outside the application package.
"""Opt-in browser regression for the docs hero's authored motion.

Requires the export dependencies and tools documented in README.md.
The ordinary logo tests do not install or launch a browser.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image, ImageChops
from quarter_turn import encode, render_frames


@pytest.mark.skipif(
    any(shutil.which(tool) is None for tool in ("chromium", "avifenc", "avifdec")),
    reason="Quarter turn export requires Chromium and libavif tools",
)
def test_quarter_turn_moves_then_returns_to_the_transparent_mark(tmp_path: Path) -> None:
    """Render real artwork, verify rest/motion/alpha, and encode a finite sequence."""
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=shutil.which("chromium"))
        frames = render_frames(browser, tmp_path)
        browser.close()
    assert len(frames) == 148
    with Image.open(frames[0]) as first, Image.open(frames[-1]) as last, Image.open(frames[60]) as turn:
        assert first.size == (384, 384)
        assert first.mode == "RGBA"
        assert first.getchannel("A").getextrema() == (0, 255)
        assert first.tobytes() == last.tobytes()
        # The central room really changes; a frozen or empty export must fail.
        assert ImageChops.difference(first, turn).convert("RGB").crop((100, 50, 280, 290)).getbbox()
    output = tmp_path / "quarter-turn.avif"
    encode(frames, output)
    info = subprocess.run(["avifdec", "--info", str(output)], check=True, capture_output=True, text=True).stdout
    assert re.search(r"Repeat Count\s*:\s*0\b", info)
    assert "30 timescales per second, 4.93 seconds (148 timescales), 148 frames" in info

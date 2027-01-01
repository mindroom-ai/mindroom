# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["pillow==13.0.0", "playwright==1.66.0"]
# ///
"""Export the docs homepage Quarter turn from repository artwork.

Run: uv run assets/logo/quarter_turn.py
Requires Chromium and avifenc on the executable search path; see README.md.
This developer-only renderer is never loaded by the website.
"""

from __future__ import annotations

import argparse
import base64
import io
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from playwright.sync_api import Browser

ROOT = Path(__file__).resolve().parent
FPS = 30
FRAME_COUNT = 148
# Preserve the first approved export's container date, making identical renders byte-reproducible.
CONTAINER_TIME = "1797205212"  # 2026-12-13T23:40:12Z


def render_frames(browser: Browser, directory: Path) -> list[Path]:
    """Prepare glass textures from the SVG, then sample the authored 3D motion."""
    page = browser.new_page(viewport={"width": 1080, "height": 1080}, device_scale_factor=1.5, reduced_motion="reduce")
    artwork = (ROOT / "logo-mark-animated.svg").read_text().split("?>", 1)[1]
    page.set_content("<style>body{margin:0}svg{width:1080px;height:1080px;display:block}</style>" + artwork)
    textures = []
    for kind in ("plate", "back"):
        if kind == "back":
            page.add_style_tag(content="#central-cube{display:none}")
        with Image.open(io.BytesIO(page.screenshot(omit_background=True))) as screenshot:
            texture = io.BytesIO()
            screenshot.convert("RGBA").resize((1080, 1080), Image.Resampling.LANCZOS).save(
                texture,
                format="WEBP",
                quality=97,
                method=6,
            )
        textures.append("data:image/webp;base64," + base64.b64encode(texture.getvalue()).decode())
    page.close()

    page = browser.new_page(reduced_motion="reduce")
    page.set_content('<canvas id="output" width="384" height="384"></canvas>')
    page.add_script_tag(path=ROOT / "quarter_turn.js")
    page.evaluate(
        "async ([plate, rear]) => {source.src=plate; back.src=rear; await Promise.all([source.decode(), back.decode()]);}",
        textures,
    )
    frames = []
    for index in range(FRAME_COUNT):
        data = page.evaluate("milliseconds => renderQuarterTurn(milliseconds)", index * 1000 / FPS)
        frame = directory / f"{index:03d}.png"
        frame.write_bytes(base64.b64decode(data))
        frames.append(frame)
    page.close()
    return frames


def encode(frames: list[Path], output: Path) -> None:
    """Encode both color and alpha tracks with zero repetitions after first play."""
    subprocess.run(
        [
            "avifenc",
            "-q",
            "55",
            "--qalpha",
            "75",
            "-s",
            "4",
            "--fps",
            str(FPS),
            "--repetition-count",
            "0",
            "--creation-time",
            CONTAINER_TIME,
            "--modification-time",
            CONTAINER_TIME,
            *(str(frame) for frame in frames),
            str(output),
        ],
        check=True,
    )


def main() -> None:
    """Run the complete opt-in export without retaining intermediate images."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT.parents[1] / "docs/assets/logo-quarter-turn.avif")
    args = parser.parse_args()
    chromium = shutil.which("chromium")
    if chromium is None or shutil.which("avifenc") is None:
        parser.error("Install Chromium and libavif's avifenc; see assets/logo/README.md.")

    # Optional export dependency; ordinary logo tests need not install Playwright.
    from playwright.sync_api import sync_playwright  # noqa: PLC0415

    with TemporaryDirectory(prefix="mindroom-quarter-turn-") as temporary, sync_playwright() as driver:
        browser = driver.chromium.launch(executable_path=chromium, args=["--disable-background-networking"])
        frames = render_frames(browser, Path(temporary))
        browser.close()
        encode(frames, args.output)


if __name__ == "__main__":
    main()

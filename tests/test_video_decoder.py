"""Decode only the requested metadata, frames and audio of an authorized synthetic clip."""

import asyncio
import base64
import io
import os
import socket
import stat
import subprocess
import sys
import wave
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import av
import pytest
from PIL import Image
from pydantic import ValidationError

from mindroom.attachments import _video_decoder
from mindroom.attachments.video import _DECODER, _NIX_LIB_DIR, VideoRead, _result, _run, _trusted_nix_seccomp_dir
from mindroom.attachments.video import _read_video as _decode
from mindroom.constants import RETAINED_MEDIA_MAX_BYTES
from tests.support.video import clip_bytes

_isolated_decoder = pytest.mark.skipif(sys.platform not in {"linux", "darwin"}, reason="No video sandbox on this OS")
_NIX_SECCOMP = "/nix/store/00000000000000000000000000000000-libseccomp-2.6.1-lib/lib"


_read_video = partial(_decode, audio_url_limit=50 * 1024**2)


def _read(**options: object) -> VideoRead:
    return VideoRead.model_validate(options)


def _frame(url: str) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        return image.copy()


def test_source_cap_matches_the_isolated_decoder() -> None:
    """The standalone script cannot import MindRoom under isolated execution."""
    assert _video_decoder._MAX_INPUT == RETAINED_MEDIA_MAX_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "override",
    [
        "",
        "relative/lib",
        "/not-store/lib",
        "/nix/store/libseccomp/lib",
        f"{_NIX_SECCOMP}/../lib",
        f"{_NIX_SECCOMP}:/not-store/lib",
        f"{_NIX_SECCOMP}:",
    ],
)
async def test_video_decoder_never_inherits_ambient_loader_settings(
    monkeypatch: pytest.MonkeyPatch,
    override: str,
) -> None:
    """The actual launch, without an admitted Nix override, has exactly the original two-key environment."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/not-store/ambient")
    monkeypatch.setenv("LD_PRELOAD", "/not-store/ambient.so")
    monkeypatch.setenv("PYTHONPATH", "/not-store/ambient")
    monkeypatch.setattr("mindroom.attachments.video._NIX_LIB_DIR", override)

    class LaunchCheckedError(Exception):
        pass

    async def launch(*_args: str, **kwargs: object) -> None:
        assert kwargs["env"] == {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        assert kwargs["close_fds"] is True
        raise LaunchCheckedError

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    with pytest.raises(LaunchCheckedError):
        await _run(b"synthetic", b"{}\n", 256)


@pytest.mark.parametrize("status", ["trusted", "escape", "wrong-library", "writable", "not-root", "unsafe-store"])
def test_video_decoder_nix_store_provenance(monkeypatch: pytest.MonkeyPatch, status: str) -> None:
    """A store-shaped path is not enough: require the canonical, immutable package output and library."""
    directory = Path(_NIX_SECCOMP)
    actual_library = directory / "libseccomp.so.2.6.1"

    def resolve(path: Path, *, strict: bool) -> Path:
        assert strict
        assert path == directory / "libseccomp.so.2"
        if status == "escape":
            return Path("/not-store/libseccomp.so.2.6.1")
        if status == "wrong-library":
            return directory / "other.so"
        return actual_library

    def file_stat(path: Path) -> os.stat_result:
        if path == actual_library:
            mode = stat.S_IFREG | 0o444
        elif path == Path("/nix/store"):
            mode = stat.S_IFDIR | (0o775 if status == "unsafe-store" else 0o1775)
        elif path == Path("/nix"):
            mode = stat.S_IFDIR | 0o755
        else:
            mode = stat.S_IFDIR | (0o755 if status == "writable" else 0o555)
        uid = 123 if status == "not-root" and path == directory.parent else 0
        return os.stat_result((mode, 0, 0, 1, uid, 0, 0, 0, 0, 0))

    with monkeypatch.context() as paths:
        paths.setattr(Path, "resolve", resolve)
        paths.setattr(Path, "stat", file_stat)
        trusted = _trusted_nix_seccomp_dir(_NIX_SECCOMP)
    assert trusted == (status == "trusted")


@pytest.mark.asyncio
async def test_unsupported_video_decoder_returns_unavailable_without_launching(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unsupported OS cannot launch the decoder, even for a readable source."""
    monkeypatch.setattr("mindroom.attachments.video.sys", SimpleNamespace(platform="win32"))

    async def launch(*_args: object) -> None:
        pytest.fail("The unsupported-platform diagnostic must not start a decoder")

    monkeypatch.setattr("mindroom.attachments.video._run", launch)
    assert await _read_video(clip_bytes(), None) == "The isolated video decoder is unavailable."


@pytest.fixture
def decoder_env() -> dict[str, str]:
    """Use the same low-thread launch environment as the production child."""
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    if _trusted_nix_seccomp_dir(_NIX_LIB_DIR):
        env["LD_LIBRARY_PATH"] = _NIX_LIB_DIR
    return env


@_isolated_decoder
def test_video_decoder_isolates_before_reading_stdin(tmp_path: Path, decoder_env: dict[str, str]) -> None:
    """Probe the real child at its first stdin read, with targets that exist and allow access beforehand."""
    target = tmp_path / "accessible"
    target.write_text("readable and writable")
    script = """
import errno, mmap, os, runpy, socket, sys, unittest
from types import SimpleNamespace

def check_isolation(_size):
    raises = unittest.TestCase().assertRaises
    raises(PermissionError, os.open, sys.argv[2], os.O_RDONLY)
    raises(PermissionError, os.open, sys.argv[2], os.O_WRONLY)
    with raises(PermissionError), socket.socket() as client:
        client.settimeout(2)
        client.connect(('127.0.0.1', int(sys.argv[3])))
    raises(PermissionError, os.posix_spawn, sys.executable, [sys.executable, '-IB', '-c', 'pass'], {})
    with raises(OSError) as error:
        mmap.mmap(-1, decoder['_MEMORY_BUDGET'] + 1).close()
    assert error.exception.errno == errno.ENOMEM, error.exception
    raise SystemExit(42)

decoder = runpy.run_path(sys.argv[1])
sys.stdin = SimpleNamespace(buffer=SimpleNamespace(readline=check_isolation))
sys.exit(decoder['_main']())
"""
    with socket.create_server(("127.0.0.1", 0)) as server:
        command = [sys.executable, "-IB", "-c", script, str(_DECODER), str(target), str(server.getsockname()[1])]
        child = subprocess.run(command, capture_output=True, check=False, timeout=10, env=decoder_env)
    assert child.returncode == 42, child.stderr


@_isolated_decoder
def test_failed_video_isolation_is_unavailable_without_reading_media(
    tmp_path: Path,
    decoder_env: dict[str, str],
) -> None:
    """A real OS setup refusal leaves the shared input file offset unchanged."""
    command = [sys.executable, "-IB", str(_DECODER)]
    if sys.platform == "darwin":
        command[:0] = ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)"]
    else:
        script = """
import resource, runpy, sys
resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
runpy.run_path(sys.argv[1], run_name='__main__')
"""
        command[2:2] = ["-c", script]
    source = tmp_path / "request"
    source.write_bytes(b'{"read":null,"limit":4096}\n' + clip_bytes())
    with source.open("rb") as stdin:
        child = subprocess.run(command, stdin=stdin, capture_output=True, check=False, timeout=10, env=decoder_env)
        assert stdin.tell() == 0
    assert child.returncode == 69, child.stderr
    assert _result(child.returncode, child.stdout, metadata=True) == "The isolated video decoder is unavailable."


@_isolated_decoder
@pytest.mark.asyncio
async def test_video_metadata_reports_display_rotation_and_audio() -> None:
    """Metadata uses displayed dimensions, not coded dimensions."""
    source = clip_bytes(audio=True, rotation=90, start=3)
    # The muxer may pad the AAC stream differently across FFmpeg versions.
    with av.open(io.BytesIO(source)) as container:
        assert container.duration is not None
        duration = container.duration / av.time_base
    assert 2 < duration <= 2 + 2 * 1024 / 24000  # At most two AAC frames of padding.
    result = await _read_video(source, None)
    assert result == {
        "duration_seconds": duration,
        "width": 32,
        "height": 64,
        "source_fps": 4,
        "has_audio": True,
    }


@_isolated_decoder
@pytest.mark.asyncio
async def test_video_duration_and_frames_use_the_container_clock_when_audio_starts_first() -> None:
    """Five seconds of audio and two seconds of delayed video share the same container clock."""
    source = clip_bytes(audio=True, start=3, audio_lead=3)
    metadata = await _read_video(source, None)
    result = await _read_video(
        source,
        _read(start_seconds=3.5, end_seconds=5.5, modalities=["frames"], frames={"fps": 2}),
    )
    assert metadata == {"duration_seconds": 5, "width": 64, "height": 32, "source_fps": 4, "has_audio": True}
    assert isinstance(result, dict)
    assert [frame["timestamp_seconds"] for frame in dict(result)["frames"]] == [3.5, 4.0, 4.5]


@_isolated_decoder
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["finalized", "live", "live-no-default-duration"])
async def test_video_webm_reads_through_the_last_frame(mode: str) -> None:
    """Packet timing gives the relative extent whether WebM headers omit duration or include the start offset."""

    class UnseekableOutput(io.BytesIO):
        def seekable(self) -> bool:
            return False

    finalized = mode == "finalized"
    default_duration = mode != "live-no-default-duration"
    output = io.BytesIO() if finalized else UnseekableOutput()
    with av.open(output, "w", format="webm", options={} if finalized else {"live": "1"}) as container:
        video = container.add_stream("libvpx-vp9", rate=10)
        video.width, video.height = 64, 32
        image = Image.new("RGB", (64, 32), "red")
        for index in range(30):
            frame = av.VideoFrame.from_image(image)
            frame.pts = 30 + index
            container.mux(video.encode(frame))
        container.mux(video.encode(None))
    source = output.getvalue()
    if not default_duration:
        # Replace the 100 ms Matroska DefaultDuration element with an equal-sized Void.
        element = bytes.fromhex("23 e3 83 84 05 f5 e1 00")
        assert source.count(element) == 1
        source = source.replace(element, b"\xec\x86" + bytes(6))
    with av.open(io.BytesIO(source)) as container:
        stream = container.streams.video[0]
        assert container.start_time == 3_000_000
        assert container.duration == (6_000_000 if finalized else None)
        assert stream.duration is None
        assert (stream.average_rate or stream.guessed_rate) == 10
        packets = [(packet.pts, packet.duration) for packet in container.demux(stream) if packet.pts is not None]
        assert packets == [(pts, 100 if default_duration else 0) for pts in range(3000, 6000, 100)]

    metadata = await _read_video(source, None)
    assert metadata == {"duration_seconds": 3, "width": 64, "height": 32, "source_fps": 10, "has_audio": False}
    result = await _read_video(
        source,
        _read(start_seconds=2.9, end_seconds=3.1, modalities=["frames"], frames={"fps": 2}),
    )
    assert isinstance(result, dict), result
    (frame,) = dict(result)["frames"]
    assert frame["timestamp_seconds"] == 2.9
    assert _frame(frame["image_url"]).getpixel((0, 0))[0] > 240


@_isolated_decoder
@pytest.mark.asyncio
async def test_video_matroska_duration_excludes_the_start_offset() -> None:
    """A finalized Matroska clip starts at three seconds but is only six seconds long."""
    result = await _read_video(clip_bytes(start=3, seconds=6, container_format="matroska"), None)
    assert result == {"duration_seconds": 6, "width": 64, "height": 32, "source_fps": 4, "has_audio": False}


@_isolated_decoder
@pytest.mark.asyncio
async def test_video_decoder_rejects_mpeg_transport_stream() -> None:
    """MPEG-TS is not admitted by the bounded Responses decoder."""
    source = clip_bytes(seconds=6, container_format="mpegts")
    assert await _read_video(source, None) == "The video could not be decoded safely."


@_isolated_decoder
@pytest.mark.asyncio
async def test_video_frames_are_cropped_then_scaled_at_requested_source_times() -> None:
    """The source's nonzero container clock is not exposed as the timestamp, and the end is exclusive."""
    result = await _read_video(
        clip_bytes(start=3),
        _read(
            start_seconds=0.5,
            end_seconds=1.5,
            modalities=["frames"],
            frames={
                "fps": 2,
                "crop": {"x": 32, "y": 0, "width": 32, "height": 32},
                "size": {"width": 15, "height": 9},
            },
        ),
    )
    assert isinstance(result, dict)
    frames = dict(result)["frames"]
    assert [frame["timestamp_seconds"] for frame in frames] == [0.5, 1.0]
    blue, green = [_frame(frame["image_url"]) for frame in frames]
    assert blue.size == green.size == (15, 9)
    assert blue.getpixel((0, 0))[2] > 240
    assert green.getpixel((0, 0))[1] > 240


@_isolated_decoder
@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
async def test_video_reads_large_sources_at_native_resolution(size: tuple[int, int]) -> None:
    """Raw AVI and high-detail frames exercise the real child beyond both old byte limits."""
    output = io.BytesIO()
    image = Image.effect_noise(size, 90).convert("RGB")
    with av.open(output, "w", format="avi") as container:
        stream = container.add_stream("rawvideo", rate=2)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        for _ in range(2):
            container.mux(stream.encode(av.VideoFrame.from_image(image)))
        container.mux(stream.encode(None))
    source = output.getvalue()
    result = await _read_video(source, _read(start_seconds=0, end_seconds=1, modalities=["frames"], frames={"fps": 2}))
    assert isinstance(result, dict), result
    assert "frames" in result
    first, second = result["frames"]
    assert _frame(first["image_url"]).size == _frame(second["image_url"]).size == size
    if size == (3840, 2160):
        assert len(source) > 20 * 1024**2
        assert (
            sum(len(base64.b64decode(frame["image_url"].split(",", 1)[1])) for frame in (first, second)) > 4 * 1024**2
        )


@_isolated_decoder
@pytest.mark.asyncio
@pytest.mark.parametrize("fps", [256, 512, 513])
async def test_video_frame_count_is_bounded_at_high_fps(fps: int) -> None:
    """The sample count, not an arbitrary FPS ceiling, bounds a one-second read."""
    result = await _read_video(
        clip_bytes(rate=256),
        _read(start_seconds=0, end_seconds=1, modalities=["frames"], frames={"fps": fps}),
    )
    if fps > 512:
        assert isinstance(result, str)
        assert "shorter interval" in result
    else:
        assert isinstance(result, dict)
        assert "frames" in result
        assert len(result["frames"]) == 256


@_isolated_decoder
@pytest.mark.asyncio
async def test_video_frame_tolerance_cannot_sample_at_the_exclusive_end() -> None:
    """An instant at the end is excluded even if a decoded frame lands just before it."""
    result = await _read_video(
        clip_bytes(seconds=49),
        _read(start_seconds=0.00001, end_seconds=48.00001, modalities=["frames"], frames={"fps": 2}),
    )
    assert isinstance(result, dict)
    frames = dict(result)["frames"]
    assert len(frames) == 96
    assert frames[-1]["timestamp_seconds"] == 47.5


@_isolated_decoder
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("modalities", "audio"),
    [(["audio"], True), (["frames", "audio"], True), (["frames", "audio"], False)],
)
async def test_video_audio_only_combined_and_silent(modalities: list[str], audio: bool) -> None:
    """Audio clips contain only the requested half-second of source audio, if any."""
    result = await _read_video(
        clip_bytes(audio=audio),
        _read(
            start_seconds=1,
            end_seconds=1.5,
            modalities=modalities,
            frames={"fps": 2} if "frames" in modalities else None,
        ),
    )
    assert isinstance(result, dict)
    assert ("frames" in result) == ("frames" in modalities)
    assert ("audio" in result) == audio
    if audio:
        sound = dict(result)["audio"]
        assert sound["start_seconds"] == 1
        with wave.open(io.BytesIO(base64.b64decode(sound["audio_url"].split(",", 1)[1]))) as wav:
            assert wav.getnframes() / wav.getframerate() == 0.5
            assert wav.readframes(10) != bytes(20)


@_isolated_decoder
@pytest.mark.asyncio
@pytest.mark.parametrize("bad_source", [b"broken", b"#EXTM3U\n#EXTINF:1\nfile:///private/not-a-video.mp4\n"])
async def test_video_decoder_rejects_unknown_container_without_host_details(bad_source: bytes) -> None:
    """Corrupt videos and external-reference manifests fail as sanitized diagnostics."""
    result = await _read_video(bad_source, None)
    assert result == "The video could not be decoded safely."


@_isolated_decoder
@pytest.mark.asyncio
async def test_video_decoder_never_returns_partial_over_budget_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decoder stops before carrying even one image over the caller's remaining budget."""
    child_results = []

    async def run(source: bytes, header: bytes, limit: int) -> tuple[int, bytes]:
        result = await _run(source, header, limit)
        child_results.append(result)
        return result

    monkeypatch.setattr("mindroom.attachments.video._run", run)
    result = await _read_video(
        clip_bytes(),
        _read(start_seconds=0, end_seconds=2, modalities=["frames"], frames={"fps": 4}),
        limit=300,
    )
    assert isinstance(result, str)
    assert "shorter" in result
    assert "Available result budget: 300 bytes." in result
    assert child_results == [(0, b'"limits"')]


@_isolated_decoder
@pytest.mark.asyncio
async def test_cancelled_read_stops_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancellation kills and reaps the child instead of leaving a native decode running."""
    spawned: asyncio.Future[asyncio.subprocess.Process] = asyncio.Future()
    original = asyncio.create_subprocess_exec

    async def launch(*_args: str, **kwargs: object) -> asyncio.subprocess.Process:
        child = await original(sys.executable, "-I", "-c", "import time; time.sleep(30)", **kwargs)
        spawned.set_result(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    read = asyncio.create_task(_read_video(clip_bytes(), None))
    child = await spawned
    read.cancel()
    with pytest.raises(asyncio.CancelledError):
        await read
    assert child.returncode is not None


@pytest.mark.parametrize(
    "options",
    [
        {"start_seconds": -0.1},
        {"end_seconds": float("inf")},
        {"frames": {"fps": "2"}},
        {"frames": {"fps": 0}},
        {"frames": {"fps": 2, "crop": {"x": -1, "y": 0, "width": 1, "height": 1}}},
    ],
)
def test_invalid_video_parameters_are_rejected_before_decoding(options: dict[str, object]) -> None:
    """No coercion, unbounded numbers or nonsensical geometry reach the decoder."""
    request = {"start_seconds": 0, "end_seconds": 1, "modalities": ["frames"], "frames": {"fps": 2}} | options
    with pytest.raises(ValidationError):
        VideoRead.model_validate(request)

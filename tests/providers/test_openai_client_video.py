"""Decode only the requested metadata, frames and audio of an authorized synthetic clip."""

import asyncio
import base64
import io
import os
import stat
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import av
import pytest
from PIL import Image
from pydantic import ValidationError

from mindroom.constants import RETAINED_MEDIA_MAX_BYTES
from mindroom.llm.media import Video
from mindroom.llm.messages import Message
from mindroom.providers.openai import _video_decoder, client_video
from mindroom.providers.openai.client_video import (
    VideoExchangeBudget,
    VideoRead,
    _read_video,
    _run,
    _trusted_nix_seccomp_dir,
    video_sources,
)
from tests.support.video import clip_bytes

_linux_decoder = pytest.mark.skipif(sys.platform != "linux", reason="The decoder requires the Linux process sandbox")
_NIX_SECCOMP = "/nix/store/00000000000000000000000000000000-libseccomp-2.6.1-lib/lib"


def _read(**options: object) -> VideoRead:
    return VideoRead.model_validate(options)


def _frame(url: str) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
        return image.copy()


def test_source_cap_matches_the_isolated_decoder() -> None:
    """The standalone script cannot import MindRoom under isolated execution."""
    assert _video_decoder._MAX_INPUT == RETAINED_MEDIA_MAX_BYTES


@pytest.mark.parametrize("size", [64, 65])
def test_video_source_admission_bounds_bytes_and_stamped_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    size: int,
) -> None:
    """Retained paths and immutable bytes share the same admission boundary."""
    monkeypatch.setattr(client_video, "RETAINED_MEDIA_MAX_BYTES", 64)
    payload = b"v" * size
    path = tmp_path / "retained.mp4"
    path.write_bytes(payload)
    admitted = video_sources([Message(role="user", videos=[Video(filepath=str(path)), Video(content=payload)])])
    assert [source.read() for source in admitted.values()] == ([payload, payload] if size == 64 else [])


@pytest.mark.parametrize("kind", ["image", "audio"])
@pytest.mark.parametrize("over", [False, True])
def test_video_inline_part_boundary(monkeypatch: pytest.MonkeyPatch, kind: str, over: bool) -> None:
    """The image limit applies before base64 encoding; the audio limit includes the complete data URL."""
    raw = b"sample" * 8 + b"!"  # Padding matters at the exact decoded image boundary.
    url = f"data:{kind}/{'jpeg' if kind == 'image' else 'wav'};base64,{base64.b64encode(raw).decode('ascii')}"
    monkeypatch.setattr(client_video, "_MAX_INLINE_PART_BYTES", (len(raw) if kind == "image" else len(url)) - over)
    assert VideoExchangeBudget().accept({"type": f"input_{kind}", f"{kind}_url": url}) is not over


@pytest.mark.parametrize("over", [False, True])
def test_video_exchange_byte_boundary(monkeypatch: pytest.MonkeyPatch, over: bool) -> None:
    """Ordinary inline file bytes also take space in a private exchange's request body."""
    prefix = {"type": "input_file", "file_data": "data:application/pdf;base64,AAAA"}
    budget = VideoExchangeBudget()
    assert budget.accept(prefix)
    assert budget.used_bytes >= len(prefix["file_data"])
    monkeypatch.setattr(client_video, "_MAX_EXCHANGE_BYTES", budget.used_bytes)
    if over:
        prefix["file_data"] += "A"
    assert VideoExchangeBudget().accept(prefix) is not over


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
    monkeypatch.setattr("mindroom.providers.openai.client_video._NIX_LIB_DIR", override)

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
async def test_non_linux_video_decoder_returns_unavailable_without_launching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the Linux sandbox may launch the decoder, even for a readable source."""
    monkeypatch.setattr("mindroom.providers.openai.client_video.sys", SimpleNamespace(platform="darwin"))

    async def launch(*_args: object) -> None:
        pytest.fail("The non-Linux diagnostic must not start a decoder")

    monkeypatch.setattr("mindroom.providers.openai.client_video._run", launch)
    assert await _read_video(clip_bytes(), None) == "The isolated video decoder is unavailable."


@_linux_decoder
@pytest.mark.asyncio
async def test_video_metadata_reports_display_rotation_and_audio() -> None:
    """Metadata uses displayed dimensions, not coded dimensions."""
    result = await _read_video(clip_bytes(audio=True, rotation=90, start=3), None)
    # The shifted AAC stream starts one priming frame earlier than the video.
    assert result == {
        "duration_seconds": pytest.approx(2 + 1024 / 24000, abs=1e-6),
        "width": 32,
        "height": 64,
        "source_fps": 4,
        "has_audio": True,
    }


@_linux_decoder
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


@_linux_decoder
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


@_linux_decoder
@pytest.mark.asyncio
async def test_video_matroska_duration_excludes_the_start_offset() -> None:
    """A finalized Matroska clip starts at three seconds but is only six seconds long."""
    result = await _read_video(clip_bytes(start=3, seconds=6, container_format="matroska"), None)
    assert result == {"duration_seconds": 6, "width": 64, "height": 32, "source_fps": 4, "has_audio": False}


@_linux_decoder
@pytest.mark.asyncio
async def test_video_decoder_rejects_mpeg_transport_stream() -> None:
    """MPEG-TS is not admitted by the bounded Responses decoder."""
    source = clip_bytes(seconds=6, container_format="mpegts")
    assert await _read_video(source, None) == "The video could not be decoded safely."


@_linux_decoder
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


@_linux_decoder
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


@_linux_decoder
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


@_linux_decoder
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


@_linux_decoder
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


@_linux_decoder
@pytest.mark.asyncio
@pytest.mark.parametrize("bad_source", [b"broken", b"#EXTM3U\n#EXTINF:1\nfile:///private/not-a-video.mp4\n"])
async def test_video_decoder_rejects_unknown_container_without_host_details(bad_source: bytes) -> None:
    """Corrupt videos and external-reference manifests fail as sanitized diagnostics."""
    result = await _read_video(bad_source, None)
    assert result == "The video could not be decoded safely."


@_linux_decoder
@pytest.mark.asyncio
async def test_video_decoder_never_returns_partial_over_budget_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """The decoder stops before carrying even one image over the caller's remaining budget."""
    child_results = []

    async def run(source: bytes, header: bytes, limit: int) -> tuple[int, bytes]:
        result = await _run(source, header, limit)
        child_results.append(result)
        return result

    monkeypatch.setattr("mindroom.providers.openai.client_video._run", run)
    result = await _read_video(
        clip_bytes(),
        _read(start_seconds=0, end_seconds=2, modalities=["frames"], frames={"fps": 4}),
        limit=300,
    )
    assert isinstance(result, str)
    assert "shorter" in result
    assert "Available result budget: 300 bytes." in result
    assert child_results == [(0, b'"limits"')]


@_linux_decoder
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

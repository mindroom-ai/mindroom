"""Small synthetic videos for file and provider tests."""

import io
from fractions import Fraction

import av
from PIL import Image


def clip_bytes(
    *,
    audio: bool = False,
    rotation: int = 0,
    start: int = 0,
    container_format: str = "mp4",
    audio_lead: int = 0,
) -> bytes:
    """Make two seconds of video with a red left half and a blue then green right half, optionally led by audio."""
    output = io.BytesIO()
    with av.open(output, "w", format=container_format) as container:
        video = container.add_stream("mpeg4", rate=4)
        video.width, video.height = 64, 32
        video.set_display_rotation(rotation)
        sound = container.add_stream("aac", rate=24000, layout="mono") if audio else None
        for index in range(8):
            image = Image.new("RGB", (64, 32), "red")
            image.paste("blue" if index < 4 else "lime", (32, 0, 64, 32))
            frame = av.VideoFrame.from_image(image)
            frame.pts = start * 4 + index
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode(None):
            container.mux(packet)
        if sound is not None:
            samples = (2 + audio_lead) * 24000
            frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
            frame.sample_rate = 24000
            frame.time_base = Fraction(1, 24000)
            frame.pts = (start - audio_lead) * 24000
            frame.planes[0].update(b"\x00\x30" * samples)
            for packet in sound.encode(frame):
                container.mux(packet)
            for packet in sound.encode(None):
                container.mux(packet)
    return output.getvalue()

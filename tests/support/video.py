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
    seconds: int = 2,
    rate: int = 4,
) -> bytes:
    """Make a clip with a red left half and a blue then green right half, optionally led by audio."""
    output = io.BytesIO()
    with av.open(output, "w", format=container_format) as container:
        video = container.add_stream("mpeg4", rate=rate)
        video.width, video.height = 64, 32
        video.set_display_rotation(rotation)
        sound = container.add_stream("aac", rate=24000, layout="mono") if audio else None
        for index in range(seconds * rate):
            image = Image.new("RGB", (64, 32), "red")
            image.paste("blue" if index < rate else "lime", (32, 0, 64, 32))
            frame = av.VideoFrame.from_image(image)
            frame.pts = start * rate + index
            container.mux(video.encode(frame))
        container.mux(video.encode(None))
        if sound is not None:
            samples = (seconds + audio_lead) * 24000
            frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
            frame.sample_rate = 24000
            frame.time_base = Fraction(1, 24000)
            frame.pts = (start - audio_lead) * 24000
            frame.planes[0].update(b"\x00\x30" * samples)
            container.mux(sound.encode(frame))
            container.mux(sound.encode(None))
    return output.getvalue()

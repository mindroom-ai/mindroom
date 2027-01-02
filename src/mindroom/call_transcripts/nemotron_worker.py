"""Fixed offline worker, executed directly with Python -I; the only pipe data are audio and numbers."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import struct
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray
    from torch import Tensor

__all__ = ["CHANNELS", "FRAME_SAMPLES", "HEADER", "MAX_CLIPS", "MAX_MEDIA_SECONDS", "RATE", "SEPARATOR_SAMPLES"]

RATE = 16_000
FRAME_SAMPLES = 160  # 10 ms between output logits, despite 8x encoder subsampling.
SEPARATOR_SAMPLES = 1280  # 80 ms clip-gap threshold and silence padding.
CHANNELS = 8  # Voices the model can tell apart; it returns one 0-255 activity score for each per frame.
MAX_CLIPS = 4096
MAX_MEDIA_SECONDS = 3600
_THREADS = 4  # One thread needs over a minute for a 15-minute meeting on a desktop CPU.
HEADER = struct.Struct("!III")  # Compressed byte count, playable 16 kHz samples, leading silence samples.
_PINS = {
    "config.json": (1458, "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873"),
    "processor_config.json": (623, "91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e"),
    "model.safetensors": (396_954_592, "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6"),
}


def _verify_model(directory: Path) -> None:
    # An operator-owned directory with only the pinned artifacts cannot supply adapters or alternate loader configs.
    if not directory.is_absolute() or {path.name for path in directory.iterdir()} != _PINS.keys():
        msg = "Expected only the three pinned model artifacts"
        raise ValueError(msg)
    for name, (size, digest) in _PINS.items():
        fd = os.open(directory / name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                msg = "Invalid model artifact size or type"
                raise ValueError(msg)
            if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                msg = "Invalid model artifact digest"
                raise ValueError(msg)


def _decode(audio: bytes, samples: int) -> NDArray[np.float32]:
    """Use the declared playable extent (including Opus pre-skip and EOS trim), never packet padding."""
    # PyAV's wheel does not carry the zlib it needs. Python's own module loads one, also where the system has none.
    import zlib  # noqa: F401, PLC0415

    import av  # noqa: PLC0415 - optional worker dependencies
    import numpy as np  # noqa: PLC0415

    ogg = audio.startswith(b"OggS")
    pieces = []
    with av.open(io.BytesIO(audio), mode="r", format="ogg" if ogg else "wav") as container:
        if len(container.streams) != 1 or not container.streams.audio:
            msg = "Expected exactly one audio stream"
            raise ValueError(msg)
        codec = container.streams.audio[0].codec_context
        rate = codec.sample_rate
        if codec.name != ("opus" if ogg else "pcm_s16le") or not 8000 <= rate <= 48_000 or codec.channels != 1:
            msg = "Unsupported audio geometry"
            raise ValueError(msg)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
        seen = 0
        for frame in container.decode(audio=0):
            seen += frame.samples
            if round(seen * RATE / rate) > samples or frame.sample_rate != rate or len(frame.layout.channels) != 1:
                msg = "Decoded duration or geometry exceeds the valid upload"
                raise ValueError(msg)
            pieces.extend(out.to_ndarray()[0] for out in resampler.resample(frame))
        pieces.extend(out.to_ndarray()[0] for out in resampler.resample(None))
    if not pieces or round(seen * RATE / rate) != samples:
        msg = "Decoded audio does not match the validated duration"
        raise ValueError(msg)
    pcm = np.concatenate(pieces)
    if not samples <= len(pcm) <= samples + 1 or not np.isfinite(pcm).all():
        msg = "Resampled audio does not match the validated duration"
        raise ValueError(msg)
    return pcm[:samples]


def _read_audio() -> NDArray[np.float32]:
    import numpy as np  # noqa: PLC0415 - optional worker dependency

    pieces = []
    count = extent = size = 0
    while header := sys.stdin.buffer.read(HEADER.size):
        length, samples, separator = HEADER.unpack(header)
        count += 1
        extent += samples
        size += length
        if not (
            count <= MAX_CLIPS
            and size <= 128 * 1024**2
            and extent <= MAX_MEDIA_SECONDS * RATE
            and 0 < samples <= 30 * RATE
            and 0 < length <= 1_000_000
            and separator in {0, SEPARATOR_SAMPLES}
        ):
            msg = "Invalid recording extent"
            raise ValueError(msg)
        audio = sys.stdin.buffer.read(length)
        if len(audio) != length:
            msg = "Truncated audio"
            raise ValueError(msg)
        if separator:
            pieces.append(np.zeros(separator, dtype=np.float32))
        pieces.append(_decode(audio, samples))
    return np.concatenate(pieces)


def _predict(directory: Path, pcm: NDArray[np.float32]) -> bytes:
    import torch  # noqa: PLC0415 - optional worker dependencies
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor  # noqa: PLC0415

    torch.set_num_threads(min(_THREADS, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    processor = AutoProcessor.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.float32,
    ).eval()
    if (
        type(model).__name__ != "Nemotron3DiarizationForAudioFrameClassification"
        or type(processor).__name__ != "Nemotron3DiarizationProcessor"
        or any(value.device.type != "cpu" or value.dtype != torch.float32 for value in model.parameters())
        or (
            processor.feature_extractor.sampling_rate,
            processor.feature_extractor.hop_length,
            model.config.audio_config.subsampling_factor,
            model.config.chunk_length,
            model.config.chunk_right_context,
            model.config.head_config.num_speakers,
        )
        != (RATE, FRAME_SAMPLES, 8, 340, 40, CHANNELS)
    ):
        msg = "Unexpected Nemotron loader or geometry"
        raise ValueError(msg)
    with torch.inference_mode():
        inputs = processor(pcm, sampling_rate=RATE, return_tensors="pt")
        output = model(**inputs)
        if output.speaker_cache is not None:
            msg = "Unexpected Nemotron streaming cache"
            raise ValueError(msg)
        return _score_frames(output.logits, inputs.attention_mask, len(pcm) // FRAME_SAMPLES)


def _score_frames(logits: Tensor, mask: Tensor, valid: int) -> bytes:
    import torch  # noqa: PLC0415 - optional worker dependency

    if (
        logits.shape != (1, valid + 1, CHANNELS)
        or mask.shape != (1, valid + 1)
        or not (mask[0, :valid] == 1).all()
        or mask[0, valid] != 0
        or not torch.isfinite(logits).all()
    ):
        msg = "Unexpected Nemotron output"
        raise ValueError(msg)
    # Learned subpixel upsampling gives distinct logits at each hop; exclude the padded final row.
    return (logits[0, :valid].sigmoid() * 255).round().to(torch.uint8).numpy().tobytes()


def _main() -> None:
    directory = Path(sys.argv[1])
    _verify_model(directory)
    sys.stdout.buffer.write(_predict(directory, _read_audio()))


if __name__ == "__main__":
    _main()

"""Synthetic clips and voice scores exercise the local worker boundary and word labels."""

from __future__ import annotations

import asyncio
import fcntl
import io
import os
import signal
import struct
import sys
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from structlog.testing import capture_logs

from mindroom.call_transcripts import nemotron, nemotron_worker
from mindroom.call_transcripts.diarization import DiarizationClip, RemoteClip, attribute_remote
from mindroom.call_transcripts.nemotron import Nemotron
from mindroom.call_transcripts.ogg_opus import ogg_opus_seconds
from mindroom.call_transcripts.store import StoredLine
from mindroom.voice.word_times import transcription_words
from tests.call_transcripts.test_ogg_opus import _many_packets
from tests.call_transcripts.test_service import World, _wav

if TYPE_CHECKING:
    from collections.abc import Sequence


def _clip(
    key: str,
    at: float,
    text: str,
    *times: tuple[str, float, float],
    audio: bytes | None = None,
    seconds: float = 4,
) -> RemoteClip:
    line = StoredLine(key, "call", "owner", at, seconds, "speech", text, None, "remote")
    words = [{"word": word, "start": start, "end": end} for word, start, end in times]
    aligned = transcription_words(text, {"words": words}, seconds)
    return RemoteClip(line, key.encode() if audio is None else audio, aligned)


def _scores(*runs: tuple[int, dict[int, int]]) -> bytes:
    """Frames of 0-255 voice scores, as (number of 10 ms frames, {voice: score})."""
    return b"".join(
        bytes(voices.get(voice, 0) for voice in range(nemotron_worker.CHANNELS)) * count for count, voices in runs
    )


@pytest.mark.asyncio
async def test_frame_free_provider_projects_original_punctuation(monkeypatch: pytest.MonkeyPatch) -> None:
    """A detector gets only audio and relative seconds and can label words without a worker or frame grid."""
    first = _clip("a", 100, "Wait— really?! Yes.", ("Wait", 0.12341, 0.45789), ("Yes", 1.23456, 1.54321))
    second = _clip("b", 104.0625, "Again?", ("Again", 0.23456, 0.67891))

    async def labels(clips: Sequence[DiarizationClip]) -> tuple[tuple[int, ...], ...]:
        assert [(clip.audio, clip.seconds, clip.gap, clip.words) for clip in clips] == [
            (b"a", 4, 0.0, ((0.12341, 0.45789), (1.23456, 1.54321))),
            (b"b", 4, 0.0625, ((0.23456, 0.67891),)),
        ]
        return ((2, 1), (2,))

    async def reject_subprocess(*_args: object, **_kwargs: object) -> None:
        pytest.fail("Attribute via the frame-free provider instead of launching the local worker.")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", reject_subprocess)
    result = await attribute_remote(labels, [second, first])
    assert [(s.remote_speaker, s.text) for s in result["a"]] == [(2, "Wait— really?!"), (1, "Yes.")]
    assert [(s.remote_speaker, s.text) for s in result["b"]] == [(2, "Again?")]
    assert [s.start_ms for s in result["a"]] == pytest.approx([0, 1234.56])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("labels", "kept"),
    [
        (((1,),), set()),
        (((1,), (2, 1), (1,)), set()),
        (((), (2, 1)), {"b"}),
        (((1, 1), (2, 1)), {"b"}),
        (((True,), (2, 1)), {"b"}),
        (((17,), (2, 1)), {"b"}),
    ],
    ids=["missing-clip", "extra-clip", "missing-word", "extra-word", "bool-label", "out-of-range"],
)
async def test_unaligned_or_invalid_labels_never_shift_words(
    labels: tuple[tuple[int, ...], ...],
    kept: set[str],
) -> None:
    """Reject an unaligned batch, or just the bad row when the clip positions are intact."""
    first = _clip("a", 0, "First.", ("First", 0.1, 0.5))
    second = _clip("b", 4, "Still, here?", ("Still", 0.1, 0.5), ("here", 0.6, 1))

    async def provider(_clips: Sequence[DiarizationClip]) -> tuple[tuple[int, ...], ...]:
        return labels

    result = await attribute_remote(provider, [first, second])
    assert set(result) == kept
    if kept:
        assert [(s.remote_speaker, s.text) for s in result["b"]] == [(2, "Still,"), (1, "here?")]


def test_host_media_caps_match_the_isolated_worker(tmp_path: Path) -> None:
    """Host admission must not permit an extent the independently isolated child cannot accept."""
    remote = World(tmp_path).service._remote_speech
    assert remote._max_clips == nemotron_worker.MAX_CLIPS
    assert remote._max_media_seconds == nemotron_worker.MAX_MEDIA_SECONDS


@pytest.mark.asyncio
async def test_overlap_and_weak_evidence_keep_the_likeliest_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uncertain words stay with their speaker instead of splitting the sentence into unlabeled pieces."""
    clip = _clip(
        "a",
        0,
        "We both talked, um quietly. Right.",
        *(("We", 0.1, 0.3), ("both", 0.3, 0.6), ("talked", 0.6, 1), ("um", 1, 1.2), ("quietly", 1.2, 1.6)),
        ("Right", 2.5, 2.8),
    )

    async def scores(_model: Path, _chunks: list[nemotron._AudioChunk]) -> bytes:
        # Voice 6 alone, then both with 6 louder, a near tie, silence, and finally voice 1 after a pause.
        return _scores(
            (30, {6: 250}),
            (70, {6: 240, 1: 200}),
            (20, {6: 120, 1: 130}),
            (80, {}),
            (200, {1: 250}),
        )

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    result = await attribute_remote(Nemotron("/model"), [clip])
    assert [(segment.remote_speaker, segment.text) for segment in result["a"]] == [
        (1, "We both talked, um quietly."),
        (2, "Right."),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(("pause", "label"), [(0.0, 1), (1.0, 2)], ids=["mid-phrase", "after-pause"])
async def test_a_pause_makes_a_change_of_voice_more_likely(
    monkeypatch: pytest.MonkeyPatch,
    pause: float,
    label: int,
) -> None:
    """The same slight evidence moves a short reply after silence but not a word inside a phrase."""
    at = 1 + pause
    clip = _clip("a", 0, "Was it yes?", ("Was", 0.1, 0.5), ("it", 0.5, 1), ("yes", at, at + 0.2), seconds=3)

    async def scores(_model: Path, _chunks: list[nemotron._AudioChunk]) -> bytes:
        return _scores((100, {3: 250}), (round(pause * 100), {}), (200 - round(pause * 100), {3: 100, 5: 200}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    result = await attribute_remote(Nemotron("/model"), [clip])
    assert result["a"][-1].remote_speaker == label
    assert result["a"][-1].text.endswith("yes?")


@pytest.mark.asyncio
@pytest.mark.parametrize(("gap", "label"), [(0.0, 1), (10.0, 2)], ids=["joined", "after-silence"])
async def test_silence_between_clips_counts_as_a_pause(
    monkeypatch: pytest.MonkeyPatch,
    gap: float,
    label: int,
) -> None:
    """Packing shortens the silence between clips for the worker, not for deciding who replied."""
    first = _clip("a", 0, "Ready?", ("Ready", 3.6, 4))
    reply = _clip("b", 4 + gap, "Yes.", ("Yes", 0, 0.2))

    async def scores(_model: Path, chunks: list[nemotron._AudioChunk]) -> bytes:
        return _scores((400, {3: 250}), (chunks[1].separator // 160, {}), (400, {3: 128, 5: 192}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    result = await attribute_remote(Nemotron("/model"), [first, reply])
    assert [segment.remote_speaker for segment in result["b"]] == [label]


@pytest.mark.asyncio
async def test_a_clip_inside_an_earlier_one_does_not_hide_a_later_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorder whose clock runs behind can upload a clip that starts again within audio already covered."""
    first = _clip("a", 0, "Ready?", ("Ready", 0.1, 0.5))
    inside = _clip("b", 0.5, "Well?", ("Well", 0.6, 1), seconds=1)
    reply = _clip("c", 4, "Yes.", ("Yes", 0, 0.2))

    async def scores(_model: Path, _chunks: list[nemotron._AudioChunk]) -> bytes:
        return _scores((500, {3: 250}), (400, {3: 128, 5: 192}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    result = await attribute_remote(Nemotron("/model"), [first, inside, reply])
    assert [result[key][0].remote_speaker for key in "abc"] == [1, 1, 2]


@pytest.mark.asyncio
async def test_a_clip_inside_an_earlier_one_does_not_invent_a_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    """Speech that ended just before the next clip still counts after a shorter clip within it."""
    first = _clip("a", 0, "Ready? Go.", ("Ready", 0.1, 0.5), ("Go", 3.5, 3.9))
    inside = _clip("b", 0.5, "Well?", ("Well", 0.6, 1), seconds=1)
    reply = _clip("c", 4, "Yes.", ("Yes", 0, 0.2))

    async def scores(_model: Path, _chunks: list[nemotron._AudioChunk]) -> bytes:
        return _scores((500, {3: 250}), (400, {3: 128, 5: 176}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    result = await attribute_remote(Nemotron("/model"), [first, inside, reply])
    assert [result[key][0].remote_speaker for key in "abc"] == [1, 1, 1]


@pytest.mark.asyncio
async def test_an_unusable_model_is_reported(tmp_path: Path) -> None:
    """The transcript still posts, so only the log tells an operator that the installation is broken."""
    clip = _clip("a", 0, "Hello.", ("Hello", 0.1, 0.5), audio=_wav(4))
    with capture_logs() as logs:
        assert await attribute_remote(Nemotron(str(tmp_path / "missing")), [clip]) == {}
    assert [(entry["log_level"], entry["event"]) for entry in logs] == [
        ("warning", "call_remote_speaker_worker_failed"),
    ]


@pytest.mark.asyncio
async def test_a_recording_without_any_voice_stays_unlabeled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Background noise must not be presented as a speaker."""
    clip = _clip("a", 0, "Hm.", ("Hm", 0.1, 0.5))

    async def scores(_model: Path, _chunks: list[nemotron._AudioChunk]) -> bytes:
        return _scores((400, {2: 90}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    assert await attribute_remote(Nemotron("/model"), [clip]) == {}


@pytest.mark.asyncio
async def test_labels_follow_voices_across_clips_in_time_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """Time ordering, joins, punctuation and missing word times all matter at the worker seam."""
    first = _clip("a", 10, "Hello, untimed there!", ("Hello", 0.08, 0.48), ("there", 1, 1.2))
    second = _clip("b", 14.04, "Now? Again.", ("Now", 0.1, 0.5), ("Again", 1, 1.28))
    third = _clip("c", 1e12, "Back.", ("Back", 0.2, 0.5))

    async def scores(_model: Path, clips: list[nemotron._AudioChunk]) -> bytes:
        assert clips == [
            nemotron._AudioChunk(b"a", 64_000, 0),
            nemotron._AudioChunk(b"b", 64_000, 0),
            nemotron._AudioChunk(b"c", 64_000, 1280),
        ]
        return _scores((400, {6: 250}), (400, {1: 250}), (8, {}), (400, {6: 250}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    output = await attribute_remote(Nemotron("/model"), [third, first, second])
    assert {key: [(s.remote_speaker, s.text) for s in result] for key, result in output.items()} == {
        "a": [(1, "Hello, untimed there!")],
        "b": [(2, "Now? Again.")],
        "c": [(1, "Back.")],
    }


@pytest.mark.asyncio
async def test_padding_uses_the_unrounded_gap_from_last_playable_coverage(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sub-sample upload cannot move a join; do not round an actual gap up to 80 ms."""
    first = _clip("a", 0, "One.", ("One", 0.1, 0.5))
    tiny = _clip("tiny", 4.04, "Hm.", seconds=1 / 48_000)
    second = _clip("b", 4.08001, "Two.", ("Two", 0.1, 0.5))
    third = _clip("c", 8.160, "Three.", ("Three", 0.1, 0.5))

    async def scores(_model: Path, chunks: list[nemotron._AudioChunk]) -> bytes:
        assert [(chunk.audio, chunk.separator) for chunk in chunks] == [(b"a", 0), (b"b", 1280), (b"c", 0)]
        return _scores((1208, {6: 250}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    assert list(await attribute_remote(Nemotron("/model"), [tiny, third, first, second])) == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_replayed_audio_is_analyzed_once_and_stays_unlabeled(monkeypatch: pytest.MonkeyPatch) -> None:
    """A duplicate upload has no trustworthy position in the call, so neither copy gets a label."""
    a = _clip("a", 0, "Hi.", ("Hi", 0.1, 0.5), audio=b"same")
    replay = _clip("b", 4, "Hi.", ("Hi", 0.1, 0.5), audio=b"same")
    c = _clip("c", 8, "Yes!", ("Yes", 0.1, 0.5))

    async def scores(_model: Path, clips: list[nemotron._AudioChunk]) -> bytes:
        assert [clip.audio for clip in clips] == [b"same", b"c"]
        return _scores((408, {0: 250}), (400, {2: 250}))

    monkeypatch.setattr(nemotron, "_run_worker", scores)
    output = await attribute_remote(Nemotron("/model"), [a, replay, c])
    assert {key: [(s.remote_speaker, s.text) for s in result] for key, result in output.items()} == {"c": [(1, "Yes!")]}


def test_worker_decodes_synthetic_wav_and_trimmed_ogg_in_memory() -> None:
    """One second in each admitted format gives exactly 16,000 mono samples, not encoder padding."""
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    wav = _wav(1)
    opus = _many_packets(count=51, final=48_312)
    assert ogg_opus_seconds(opus) == 1
    for audio in (wav, opus):
        decoded = nemotron_worker._decode(audio, 16_000)
        assert decoded.shape == (16_000,)
        with pytest.raises(ValueError, match="duration"):
            nemotron_worker._decode(audio, 15_000)


@pytest.mark.parametrize("separator", [160, 1280])
def test_worker_accepts_80_ms_separator_not_a_single_hop(monkeypatch: pytest.MonkeyPatch, separator: int) -> None:
    """The worker's audio framing still uses 80 ms separators, independent of the output hop."""
    pytest.importorskip("av")
    pytest.importorskip("numpy")
    opus = _many_packets(count=51, final=48_312)
    packet = nemotron_worker.HEADER.pack(len(opus), 16_000, separator) + opus
    with io.TextIOWrapper(io.BytesIO(packet)) as source:
        monkeypatch.setattr(sys, "stdin", source)
        if separator == 1280:
            assert nemotron_worker._read_audio().shape == (17_280,)
        else:
            with pytest.raises(ValueError, match="extent"):
                nemotron_worker._read_audio()


def test_worker_scores_all_valid_logits_and_rejects_a_nonprefix_mask() -> None:
    """Use real tensors without model artifacts, accelerator, or a mandatory torch dependency."""
    torch = pytest.importorskip("torch")
    logits = torch.full((1, 12, nemotron_worker.CHANNELS), -20.0)
    logits[0, :, 6] = 20.0
    logits[0, 1, 1] = 0.0
    mask = torch.tensor([[True] * 11 + [False]])
    assert nemotron_worker._score_frames(logits, mask, 11) == _scores(
        (1, {6: 255}),
        (1, {6: 255, 1: 128}),
        (9, {6: 255}),
    )
    mask[0, 1] = False
    mask[0, -1] = True  # Right number of valid rows, but not a prefix.
    with pytest.raises(ValueError, match="Unexpected Nemotron output"):
        nemotron_worker._score_frames(logits, mask, 11)


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "over-frame-bound"])
async def test_worker_rejects_bad_extent_before_launch(monkeypatch: pytest.MonkeyPatch, *, empty: bool) -> None:
    """Do not start the child if the batch is empty or requires more frames than the pipe permits."""

    async def reject_spawn(*_args: object, **_kwargs: object) -> None:
        pytest.fail("invalid frame extent started the worker")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", reject_spawn)
    samples = (nemotron._MAX_OUTPUT_FRAMES + 1) * nemotron_worker.FRAME_SAMPLES
    chunks = [] if empty else [nemotron._AudioChunk(b"audio", samples, 0)]
    assert await nemotron._run_worker(Path("/model"), chunks) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["timeout", "cancel-during-launch", "oversized", "truncated", "valid-long"])
async def test_worker_deadline_and_cancellation_reap_the_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    """Use a lightweight real process to prove framing, bounded reply, launch cancellation and reaping."""
    create = asyncio.create_subprocess_exec
    launched = asyncio.Event()
    release = asyncio.Event()
    processes: list[asyncio.subprocess.Process] = []
    chunks = [nemotron._AudioChunk(b"audio", 1280, 0)]
    if action == "valid-long":
        chunks = [nemotron._AudioChunk(b"audio", 480_000, 0)] * 119
        chunks.append(nemotron._AudioChunk(b"audio", 480_000, 1280))
    payload = b"".join(struct.pack("!III", len(c.audio), c.samples, c.separator) + c.audio for c in chunks)
    check = f"import sys, time; assert sys.stdin.buffer.read() == {payload!r}; "
    script = (
        check
        + {
            "timeout": "time.sleep(30)",
            "cancel-during-launch": "time.sleep(30)",
            "oversized": "sys.stdout.buffer.write(bytes(200000))",
            "truncated": "sys.stdout.buffer.write(bytes(63))",
            "valid-long": "sys.stdout.buffer.write(bytes([1]) * 360_008 * 8)",
        }[action]
    )
    stand_in = tmp_path / "worker.py"
    stand_in.write_text(script, encoding="utf-8")
    monkeypatch.setattr(nemotron, "_WORKER", stand_in)

    async def spawn(
        *argv: str,
        env: dict[str, str],
        stdin: int,
        stdout: int,
        stderr: int,
        start_new_session: bool,
    ) -> asyncio.subprocess.Process:
        assert argv[:2] == (sys.executable, "-I")
        assert argv[-1] == "/model"
        assert env["HF_HUB_OFFLINE"] == "1"
        process = await create(
            *argv,
            env=env,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=start_new_session,
        )
        processes.append(process)
        launched.set()
        if action == "cancel-during-launch":
            await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    task = asyncio.create_task(nemotron._run_worker(Path("/model"), chunks))
    await launched.wait()
    if action == "cancel-during-launch":
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif action == "timeout":
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(task, timeout=0.1)
    else:
        assert await task == (b"\x01" * 360_008 * 8 if action == "valid-long" else None)
    [process] = processes
    assert process.returncode is not None


@pytest.mark.asyncio
async def test_worker_gets_native_library_paths_but_no_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On NixOS, NumPy only loads with the library path MindRoom was started with."""
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import os, sys\n"
        "sys.stdin.buffer.read()\n"
        "ok = os.environ.get('LD_LIBRARY_PATH') == '/nix/lib' and 'OPENAI_API_KEY' not in os.environ\n"
        "sys.stdout.buffer.write(bytes([ok]) * 64)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(nemotron, "_WORKER", worker)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/nix/lib")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    assert await nemotron._run_worker(Path("/model"), [nemotron._AudioChunk(b"audio", 1280, 0)]) == b"\x01" * 64


@pytest.mark.asyncio
async def test_worker_exits_after_parent_only_sigkill_even_after_eof(tmp_path: Path) -> None:
    """The real launcher must stop the worker even after it has consumed the entire audio pipe."""
    worker = tmp_path / "worker.py"
    witness = tmp_path / "worker.lock"
    witness.touch()
    worker.write_text(
        "import fcntl, os, sys, time\n"
        "assert sys.stdin.buffer.read().endswith(b'synthetic audio')\n"
        "with open(sys.argv[1], 'w') as witness:\n"
        "    fcntl.flock(witness, fcntl.LOCK_EX)\n"
        "    print(os.getpid(), file=witness, flush=True)\n"
        "    time.sleep(30)\n",
        encoding="utf-8",
    )
    parent = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import asyncio, sys; from pathlib import Path; from mindroom.call_transcripts import nemotron as d; "
        "d._WORKER = Path(sys.argv[1]); "
        "asyncio.run(d._run_worker(Path(sys.argv[2]), [d._AudioChunk(b'synthetic audio', 1280, 0)]))",
        str(worker),
        str(witness),
    )
    pid = None
    with witness.open(encoding="utf-8") as held:

        def exited() -> bool:
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

        try:
            async with asyncio.timeout(5):
                while not (ready := witness.read_text(encoding="utf-8").strip()):  # noqa: ASYNC110 - local witness
                    await asyncio.sleep(0.01)
                pid = int(ready)
            parent.kill()  # Kill only the serving process, not its worker or group.
            assert await asyncio.wait_for(parent.wait(), 5) == -signal.SIGKILL

            async with asyncio.timeout(2):
                while not exited():  # noqa: ASYNC110 - process exit releases the witness lock
                    await asyncio.sleep(0.01)
        finally:
            if parent.returncode is None:
                parent.kill()
                await asyncio.wait_for(parent.wait(), 5)
            if pid is not None and not exited():
                with suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)

"""Stage 4: put every spoken line at its original timestamp, then swap the audio track."""
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .transcribe import Segment
from .utils import log, probe_duration, run

SR = 24000          # edge-tts native sample rate
MAX_TEMPO = 1.6     # never speed speech up more than this (still intelligible)
MIN_TEMPO = 0.85    # never slow speech down more than this (stops it sounding drugged)


def _decode(path: Path, tempo: float = 1.0) -> np.ndarray:
    """Decode an mp3 to raw 16-bit mono PCM, optionally changing speed with atempo."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if abs(tempo - 1.0) > 0.01:
        cmd += ["-filter:a", f"atempo={tempo:.4f}"]
    cmd += ["-f", "s16le", "-ac", "1", "-ar", str(SR), "-"]
    return np.frombuffer(run(cmd, capture_stdout=True), dtype=np.int16)


def _fit_clip(path: Path, seg: Segment, window: float) -> np.ndarray:
    """Return the clip adjusted (speed) so it fits its slot in the timeline."""
    pcm = _decode(path)
    natural = len(pcm) / SR
    original = max(seg.end - seg.start, 0.1)

    if natural > window:                       # too long -> speed up
        tempo = min(natural / window, MAX_TEMPO)
    elif natural < original:                   # shorter than the speaker -> slow slightly
        tempo = max(natural / original, MIN_TEMPO)
    else:
        return pcm
    return _decode(path, tempo)


def build_dub_track(segments: list[Segment], clips: list[Path | None],
                    total_duration: float, out_wav: Path) -> None:
    """Mix all clips into one silent-padded track exactly as long as the video."""
    track = np.zeros(int(total_duration * SR), dtype=np.int16)

    jobs = []
    for i, (seg, clip) in enumerate(zip(segments, clips)):
        if clip is None:
            continue
        # The slot a line may use: from its start until the next line starts.
        if i + 1 < len(segments):
            window = segments[i + 1].start - seg.start
        else:
            window = (seg.end - seg.start) + 3.0
        window = max(window, seg.end - seg.start, 0.5)
        jobs.append((seg, clip, window))

    workers = min(8, os.cpu_count() or 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda j: _fit_clip(j[1], j[0], j[2]), jobs)
        for (seg, _, _), pcm in tqdm(zip(jobs, results), total=len(jobs),
                                     desc="timing", unit="line"):
            start = int(seg.start * SR)
            end = min(start + len(pcm), len(track))
            if start >= len(track):
                continue
            piece = pcm[: end - start].astype(np.int32)
            mixed = track[start:end].astype(np.int32) + piece   # sum if two lines overlap
            track[start:end] = np.clip(mixed, -32768, 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(track.tobytes())


def mux(video: Path, dub_wav: Path, out_video: Path) -> None:
    """Copy the video stream untouched (no re-encode); only the audio is new."""
    run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(dub_wav),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         str(out_video)])


def remix(video: Path, segments, clips, work_dir: Path, out_video: Path) -> None:
    duration = probe_duration(video)
    wav = work_dir / "dubbed_track.wav"
    log("Placing each line at its original timestamp...")
    build_dub_track(segments, clips, duration, wav)
    log("Replacing the audio track (video is copied, not re-encoded)...")
    mux(video, wav, out_video)

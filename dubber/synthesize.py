"""Stage 3: English text -> natural speech with edge-tts (free Microsoft neural voices)."""
import asyncio
from pathlib import Path

import edge_tts
from tqdm import tqdm

from .transcribe import Segment
from .utils import log

CONCURRENCY = 8   # parallel requests; high enough to be fast, low enough not to get throttled
RETRIES = 3


async def _speak(text: str, voice: str, rate: str, out: Path, sem: asyncio.Semaphore) -> bool:
    if out.exists() and out.stat().st_size > 0:
        return True
    async with sem:
        for attempt in range(RETRIES):
            try:
                await edge_tts.Communicate(text, voice, rate=rate).save(str(out))
                return True
            except Exception as exc:  # network hiccup, throttling...
                if attempt == RETRIES - 1:
                    log(f"TTS failed for a segment, skipping it ({exc.__class__.__name__}).")
                    return False
                await asyncio.sleep(1.5 * (attempt + 1))
    return False


async def _speak_all(segments, voice, rate, clip_dir) -> list[Path | None]:
    sem = asyncio.Semaphore(CONCURRENCY)
    paths = [clip_dir / f"{i:05d}.mp3" for i in range(len(segments))]
    ok = [False] * len(segments)

    with tqdm(total=len(segments), desc="speaking", unit="line") as bar:
        async def one(i):
            ok[i] = await _speak(segments[i].text, voice, rate, paths[i], sem)
            bar.update(1)

        await asyncio.gather(*(one(i) for i in range(len(segments))))
    return [p if good else None for p, good in zip(paths, ok)]


def synthesize_all(segments: list[Segment], work_dir: Path, voice: str, rate: str) -> list[Path | None]:
    clip_dir = work_dir / "tts"
    clip_dir.mkdir(exist_ok=True)
    return asyncio.run(_speak_all(segments, voice, rate, clip_dir))

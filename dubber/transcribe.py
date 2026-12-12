"""Stage 2: speech -> English text with timestamps (faster-whisper)."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from tqdm import tqdm

from .utils import log


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _pick_device(preference: str = "auto") -> tuple[str, str]:
    if preference == "cpu":
        return "cpu", "int8"
    if preference == "cuda":
        return "cuda", "float16"

    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def merge_short(segments: list[Segment], min_len=2.0, max_len=12.0, max_gap=0.4) -> list[Segment]:
    """Join tiny neighbouring segments: one longer sentence sounds far more natural
    in TTS than three choppy fragments."""
    merged: list[Segment] = []
    for seg in segments:
        if merged:
            prev = merged[-1]
            short = (prev.end - prev.start) < min_len
            close = (seg.start - prev.end) <= max_gap
            fits = (seg.end - prev.start) <= max_len
            if short and close and fits:
                prev.end = seg.end
                prev.text = f"{prev.text} {seg.text}"
                continue
        merged.append(Segment(seg.start, seg.end, seg.text))
    return merged


def transcribe_and_translate(
    audio: Path, work_dir: Path, model_size: str, device_preference: str = "auto"
) -> list[Segment]:
    cache = work_dir / "segments.json"
    if cache.exists():
        log("Found cached translation (segments.json), reusing it.")
        return [Segment(**s) for s in json.loads(cache.read_text(encoding="utf-8"))]

    from faster_whisper import WhisperModel

    device, compute = _pick_device(device_preference)
    log(f"Loading Whisper '{model_size}' on {device} ({compute})...")
    model = WhisperModel(model_size, device=device, compute_type=compute)

    # task="translate": Whisper listens in the original language and writes English
    # directly, keeping timestamps. condition_on_previous_text=False stops the
    # model from getting stuck repeating itself on long (2h) videos.
    raw, info = model.transcribe(
        str(audio),
        task="translate",
        vad_filter=True,
        beam_size=5,
        condition_on_previous_text=False,
    )
    log(f"Detected language: {info.language} (confidence {info.language_probability:.0%})")

    segments: list[Segment] = []
    with tqdm(total=round(info.duration), unit="s", desc="translating") as bar:
        done = 0
        for s in raw:
            text = s.text.strip()
            if text:
                segments.append(Segment(s.start, s.end, text))
            advance = min(round(s.end), round(info.duration)) - done
            if advance > 0:
                bar.update(advance)
                done += advance

    segments = merge_short(segments)
    cache.write_text(json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=1),
                     encoding="utf-8")
    log(f"{len(segments)} dubbing segments ready.")
    return segments

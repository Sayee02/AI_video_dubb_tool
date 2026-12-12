# Automated Video Dubbing

YouTube URL (any language) -> same video with English dubbed audio.

```
python dub.py "https://www.youtube.com/watch?v=VIDEO_ID" [--model small|medium|large-v3] [--voice en-US-GuyNeural] [--fresh]
```

## Pipeline
| Stage | File | Tool |
|---|---|---|
| 1 Download + audio extract | `dubber/download.py` | yt-dlp, ffmpeg |
| 2 Transcribe + translate to English (timestamps) | `dubber/transcribe.py` | faster-whisper (`task="translate"`) |
| 3 Natural English voice | `dubber/synthesize.py` | edge-tts (parallel requests, retries) |
| 4 Time-fit, mix, replace audio | `dubber/remix.py` | numpy + ffmpeg `atempo`, video stream copied |
| CLI, progress, timing report | `dub.py` | |

## Design decisions
- **faster-whisper** over openai-whisper: same models, ~4x faster, lower memory (matters for 2 h videos).
- Whisper `translate` gives English text directly with timestamps; short segments are merged so TTS sounds natural.
- Each line may use the gap until the next line starts; if still too long it is sped up (max 1.6x), if too short slowed (min 0.85x).
- Video is stream-copied (`-c:v copy`): no quality loss, fast export.
- Each stage caches to `output/<video_id>/`, so a crashed long run resumes. Use `--fresh` for clean timing.
- `output/<id>_report.txt` records per-stage and total processing time.

## Requirements
Python 3.10+, ffmpeg + ffprobe on PATH, `pip install -r requirements.txt`. GPU is optional but strongly recommended for long videos.

## Possible improvements
Speaker diarization (pyannote.audio) with a distinct voice per speaker, voice cloning (Coqui XTTS), LLM polishing of translation, background-music preservation.

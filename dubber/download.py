"""Stage 1: fetch video info and download the video with yt-dlp."""
from pathlib import Path

from yt_dlp import YoutubeDL

from .utils import log, run

# Best video up to 1080p + best audio, merged into mp4. Falls back gracefully.
VIDEO_FORMAT = "bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b"


def _base_opts(cookies_from_browser: str | None) -> dict:
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True}
    if cookies_from_browser:
        opts["cookiesfrombrowser"] = (cookies_from_browser,)
    return opts


def fetch_info(url: str, cookies_from_browser: str | None = None) -> dict:
    """Get id/title/duration without downloading (used to name the work folder)."""
    with YoutubeDL(_base_opts(cookies_from_browser)) as ydl:
        info = ydl.extract_info(url, download=False)
    return {"id": info["id"], "title": info.get("title", info["id"]),
            "duration": info.get("duration")}


def download_video(url: str, work_dir: Path, cookies_from_browser: str | None = None) -> Path:
    existing = sorted(work_dir.glob("source.mp4"))
    if existing:
        log("Source video already downloaded, reusing it.")
        return existing[0]

    last_pct = {"v": -10}

    def hook(d):
        if d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                pct = d["downloaded_bytes"] / total * 100
                if pct - last_pct["v"] >= 10:
                    last_pct["v"] = pct
                    log(f"downloading... {pct:.0f}%")

    opts = _base_opts(cookies_from_browser)
    opts.update({
        "format": VIDEO_FORMAT,
        "merge_output_format": "mp4",
        "outtmpl": str(work_dir / "source.%(ext)s"),
        "progress_hooks": [hook],
    })
    with YoutubeDL(opts) as ydl:
        ydl.download([url])

    path = work_dir / "source.mp4"
    if not path.exists():
        raise RuntimeError("Download finished but source.mp4 was not found.")
    return path


def extract_audio(video: Path, work_dir: Path) -> Path:
    """16 kHz mono WAV: the format Whisper wants."""
    audio = work_dir / "audio_16k.wav"
    if not audio.exists():
        run(["ffmpeg", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(audio)])
    return audio

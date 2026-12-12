#!/usr/bin/env python3
"""Automated Video Dubbing: give it a YouTube URL, get back an English-dubbed video.

Usage:
    python dub.py "https://www.youtube.com/watch?v=XXXXXXXXXXX"
    python dub.py URL --model medium --voice en-US-GuyNeural --fresh
"""
import argparse
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads settings/keys from the .env file, if present

from dubber.download import download_video, extract_audio, fetch_info
from dubber.remix import remix
from dubber.synthesize import synthesize_all
from dubber.transcribe import transcribe_and_translate
from dubber.utils import StageTimer, check_tools, fmt_seconds, log


def parse_args():
    p = argparse.ArgumentParser(description="Dub any YouTube video into English.")
    p.add_argument("url", nargs="?", help="YouTube URL (any spoken language)")
    p.add_argument("--video-file", help="fallback: use a local video file instead of downloading")
    p.add_argument("--model", default=os.getenv("WHISPER_MODEL", "small"),
                   help="Whisper size: tiny/base/small/medium/large-v3 (bigger = better, slower)")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                   help="transcription device (use cpu if CUDA libraries are unavailable)")
    p.add_argument("--voice", default=os.getenv("TTS_VOICE", "en-US-GuyNeural"),
                   help="edge-tts English voice, e.g. en-US-AriaNeural, en-GB-RyanNeural")
    p.add_argument("--rate", default=os.getenv("TTS_RATE", "+0%"), help="base speaking speed, e.g. +10%% or -5%%")
    p.add_argument("--output-dir", default=os.getenv("OUTPUT_DIR", "output"))
    p.add_argument("--cookies-from-browser", default=os.getenv("COOKIES_FROM_BROWSER") or None, help="e.g. chrome / firefox, if YouTube asks to sign in")
    p.add_argument("--fresh", action="store_true",
                   help="delete cached work first (use this for honest timing runs)")
    args = p.parse_args()
    if not args.url and not args.video_file:
        p.error("give a YouTube URL (or --video-file)")
    return args


def main():
    args = parse_args()
    check_tools()
    out_root = Path(args.output_dir)

    if args.video_file:
        local = Path(args.video_file)
        info = {"id": local.stem, "title": local.stem}
    else:
        info = fetch_info(args.url, args.cookies_from_browser)
    log(f"Video: {info['title']}")

    work = out_root / info["id"]
    if args.fresh and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    final = out_root / f"{info['id']}_dubbed_en.mp4"

    timer = StageTimer()
    with timer.stage("1/5 Download video"):
        if args.video_file:
            video = Path(args.video_file)
        else:
            video = download_video(args.url, work, args.cookies_from_browser)
    with timer.stage("2/5 Extract audio"):
        audio = extract_audio(video, work)
    with timer.stage("3/5 Transcribe + translate to English"):
        segments = transcribe_and_translate(audio, work, args.model, args.device)
    with timer.stage("4/5 Synthesize English speech"):
        clips = synthesize_all(segments, work, args.voice, args.rate)
    with timer.stage("5/5 Remix and save video"):
        remix(video, segments, clips, work, final)

    lines = [f"Source : {args.url or args.video_file}", f"Title  : {info['title']}",
             f"Output : {final}", f"Whisper model: {args.model} | voice: {args.voice}", ""]
    lines += [f"{name:<42}{fmt_seconds(sec)}" for name, sec in timer.stages]
    lines += ["", f"TOTAL PROCESSING TIME: {fmt_seconds(timer.total)}"]
    report = "\n".join(lines)
    (out_root / f"{info['id']}_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    log("Done!")


if __name__ == "__main__":
    main()

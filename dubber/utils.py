"""Small helpers shared by every stage: logging, running ffmpeg, timing."""
import shutil
import subprocess
import time
from contextlib import contextmanager


def log(msg: str) -> None:
    print(f"[dub] {msg}", flush=True)


def check_tools() -> None:
    """Fail early with a clear message if ffmpeg is missing."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise SystemExit(
                f"'{tool}' was not found. Install ffmpeg first "
                "(Windows: winget install ffmpeg | Mac: brew install ffmpeg | "
                "Linux/Colab: apt install ffmpeg)."
            )


def run(cmd: list[str], capture_stdout: bool = False) -> bytes:
    """Run a command; raise a readable error (with ffmpeg's message) if it fails."""
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace")[-800:]
        raise RuntimeError(f"Command failed: {' '.join(cmd[:4])} ...\n{tail}")
    return proc.stdout if capture_stdout else b""


def probe_duration(path) -> float:
    out = run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_stdout=True,
    )
    return float(out.decode().strip())


def fmt_seconds(s: float) -> str:
    m, sec = divmod(int(round(s)), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {sec:02d}s" if h else f"{m}m {sec:02d}s"


class StageTimer:
    """Records how long each stage takes, so we can report total processing time."""

    def __init__(self):
        self.stages: list[tuple[str, float]] = []
        self._start = time.perf_counter()

    @contextmanager
    def stage(self, name: str):
        log(f"=== {name} ===")
        t0 = time.perf_counter()
        yield
        elapsed = time.perf_counter() - t0
        self.stages.append((name, elapsed))
        log(f"{name} finished in {fmt_seconds(elapsed)}")

    @property
    def total(self) -> float:
        return time.perf_counter() - self._start

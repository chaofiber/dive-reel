"""Extract 1 fps downscaled thumbnails (the shared input for the detectors)."""
import subprocess
import sys
from pathlib import Path

from .common import list_videos


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def _extract_one(video, frame_dir, fps, width, force):
    existing = sorted(frame_dir.glob("f_*.jpg"))
    if existing and not force:
        return existing
    frame_dir.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps},scale={width}:-1"
    out = str(frame_dir / "f_%06d.jpg")
    hw = ["ffmpeg", "-nostdin", "-y", "-hwaccel", "auto", "-i", str(video), "-vf", vf, "-q:v", "3", out]
    sw = ["ffmpeg", "-nostdin", "-y", "-i", str(video), "-vf", vf, "-q:v", "3", out]
    if _run(hw).returncode != 0:                 # fall back to software decode
        r = _run(sw)
        if r.returncode != 0:
            print(r.stderr[-600:], file=sys.stderr)
            return []
    return sorted(frame_dir.glob("f_*.jpg"))


def extract_frames(src, out, fps=1.0, width=320, force=False):
    """Sample frames from every video in `src` into `<out>/frames/<clip>/`. Cached."""
    vids = list_videos(src)
    if not vids:
        print(f"no videos in {src}", file=sys.stderr)
        return 1
    out = Path(out)
    for v in vids:
        frames = _extract_one(v, out / "frames" / v.stem, fps, width, force)
        print(f"{v.name}: {len(frames)} frames" if frames else f"{v.name}: !! no frames (skipped)")
    return 0

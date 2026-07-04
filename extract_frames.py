#!/usr/bin/env python3
"""
extract_frames.py -- sample 1 downscaled frame per second from each source
video into <outdir>/frames/<clip>/. This is the shared input for the detectors
(detect_clip.py / detect_color.py).

Uses ffmpeg with hardware-accelerated decode where available (falls back to
software). Frames are cached, so re-running -- e.g. to re-tune detection
thresholds -- is instant. Nothing is written to the source folder.

    python extract_frames.py --src /path/to/clips --outdir /path/to/work
"""
import argparse
import subprocess
import sys
from pathlib import Path

from montage_common import list_videos


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def extract(video, frame_dir, fps, width, force):
    existing = sorted(frame_dir.glob("f_*.jpg"))
    if existing and not force:
        return existing
    frame_dir.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps},scale={width}:-1"
    out = str(frame_dir / "f_%06d.jpg")
    hw = ["ffmpeg", "-nostdin", "-y", "-hwaccel", "auto", "-i", str(video),
          "-vf", vf, "-q:v", "3", out]
    sw = ["ffmpeg", "-nostdin", "-y", "-i", str(video), "-vf", vf, "-q:v", "3", out]
    if run(hw).returncode != 0:                 # fall back to software decode
        r = run(sw)
        if r.returncode != 0:
            print(r.stderr[-600:], file=sys.stderr)
            return []
    return sorted(frame_dir.glob("f_*.jpg"))


def main():
    ap = argparse.ArgumentParser(description="Extract 1fps thumbnails for detection.")
    ap.add_argument("--src", required=True, help="folder of source videos")
    ap.add_argument("--outdir", required=True, help="work/output folder")
    ap.add_argument("--fps", type=float, default=1.0, help="frames sampled per second (default 1)")
    ap.add_argument("--width", type=int, default=320, help="downscale width in px (default 320)")
    ap.add_argument("--force", action="store_true", help="re-extract even if cached")
    a = ap.parse_args()

    vids = list_videos(a.src)
    if not vids:
        print(f"no videos in {a.src}", file=sys.stderr)
        sys.exit(1)
    out = Path(a.outdir)
    for v in vids:
        frames = extract(v, out / "frames" / v.stem, a.fps, a.width, a.force)
        print(f"{v.name}: {len(frames)} frames" if frames else f"{v.name}: !! no frames (skipped)")


if __name__ == "__main__":
    main()

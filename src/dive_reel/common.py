"""Shared helpers for dive-reel."""
import csv
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def list_videos(src):
    """Source videos in a folder, sorted by name (skips macOS ._ AppleDouble files)."""
    src = Path(src)
    return sorted(p for p in src.iterdir()
                  if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("._"))


def resolve_source(src, clip_stem):
    """Find the source video matching a clip stem (extension-agnostic)."""
    for p in Path(src).glob(clip_stem + ".*"):
        if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith("._"):
            return p
    return None


def write_segments(path, rows):
    """Write the standard segments CSV.

    Rows are [clip_stem, start_hms, end_hms, dur_s, start_s, end_s].
    """
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "start_hms", "end_hms", "dur_s", "start_s", "end_s"])
        w.writerows(rows)


def clip_frame_dirs(outdir):
    """Per-clip frame folders created by `dive-reel extract`."""
    root = Path(outdir) / "frames"
    return sorted(d for d in root.iterdir() if d.is_dir()) if root.exists() else []


def median_smooth(flags, win):
    """Median-filter a boolean array over `win` samples to remove single-frame flips."""
    flags = np.asarray(flags, dtype=float)
    if win <= 1:
        return flags >= 0.5
    pad = win // 2
    x = np.pad(flags, pad, mode="edge")
    return np.array([np.median(x[i:i + win]) for i in range(len(flags))]) >= 0.5


def segments_from_flags(flags, fps, min_seg, merge_gap):
    """Turn a per-frame boolean mask into a list of [start, end] second-ranges."""
    step = 1.0 / fps
    segs, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i * step
        elif not f and start is not None:
            segs.append([start, i * step])
            start = None
    if start is not None:
        segs.append([start, len(flags) * step])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= merge_gap:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    return [s for s in merged if s[1] - s[0] >= min_seg]


def hms(t):
    return f"{int(t // 3600):02d}:{int((t % 3600) // 60):02d}:{t % 60:05.2f}"


def contact_sheet(frames, flags, fps, out_png, cols=10, thumb_every_sec=3, thumb_w=240):
    """Tile sampled thumbnails; frames flagged True get a green border."""
    step = max(1, int(thumb_every_sec * fps))
    idxs = list(range(0, len(frames), step))
    if not idxs:
        return
    thumbs = []
    for i in idxs:
        im = Image.open(frames[i]).convert("RGB")
        im.thumbnail((thumb_w, thumb_w))
        thumbs.append((i, im))
    tw = max(t.width for _, t in thumbs)
    th = max(t.height for _, t in thumbs)
    rows = (len(thumbs) + cols - 1) // cols
    pad, lab = 4, 14
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + pad + lab) + pad), (20, 20, 20))
    d = ImageDraw.Draw(sheet)
    for n, (i, t) in enumerate(thumbs):
        cx = pad + (n % cols) * (tw + pad)
        cy = pad + (n // cols) * (th + pad + lab)
        sheet.paste(t, (cx, cy))
        if flags[i]:
            d.rectangle([cx - 2, cy - 2, cx + tw + 1, cy + th + 1], outline=(0, 220, 120), width=3)
        d.text((cx, cy + th + 1), hms(i / fps), fill=(200, 200, 200))
    sheet.save(out_png)


def ffprobe_duration(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "default=nk=1:nw=1", str(path)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def ffprobe_height(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                        "-show_entries", "stream=height", "-of", "default=nk=1:nw=1",
                        str(path)], capture_output=True, text=True)
    try:
        return int(r.stdout.strip())
    except ValueError:
        return 0

#!/usr/bin/env python3
"""
detect_color.py -- torch-free baseline: flag underwater frames by color balance.

Water absorbs red light, so underwater frames are red-starved and blue/green
dominant. This scores each extracted frame on that signature. Fast, no model.

LIMITATION: it CANNOT distinguish turquoise water seen from ABOVE the surface
(from a kayak, or a clear shallow seabed) from a true underwater shot -- both
look blue-green. For footage that mixes above/below water, use detect_clip.py,
which classifies by scene content instead of color.

Reads <outdir>/frames/<clip>/ (run extract_frames.py first). Writes
segments_color.csv and per-clip contact sheets (green border = flagged frame).

    python detect_color.py --outdir /path/to/work
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from montage_common import (clip_frame_dirs, median_smooth, segments_from_flags,
                            hms, contact_sheet, write_segments)

# --- tunable thresholds -----------------------------------------------------
RED_FRAC_MAX = 0.30      # underwater: red / (r+g+b) below this ...
BLUEGREEN_MIN = 0.35     # ... AND this fraction of pixels in the cyan/blue band
STRONG_RED_MAX = 0.25    # very low red alone is enough
HUE_LO, HUE_HI = 85, 156  # cyan/green-blue band in PIL's 0-255 HSV hue scale
SAT_MIN = 40             # ignore near-gray pixels when measuring hue coverage
# ---------------------------------------------------------------------------


def frame_score(path):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    r, g, b = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
    red_frac = r / (r + g + b + 1e-6)
    hsv = np.asarray(im.convert("HSV"))
    h, s = hsv[..., 0], hsv[..., 1]
    cov = ((h >= HUE_LO) & (h <= HUE_HI) & (s >= SAT_MIN)).mean()
    return bool((red_frac < STRONG_RED_MAX) or (red_frac < RED_FRAC_MAX and cov > BLUEGREEN_MIN))


def main():
    ap = argparse.ArgumentParser(description="Color-heuristic underwater detection (no model).")
    ap.add_argument("--outdir", required=True, help="folder with frames/ and outputs")
    ap.add_argument("--fps", type=float, default=1.0, help="fps used at extraction time")
    ap.add_argument("--min-seg", type=float, default=3.0, help="drop segments shorter than this (s)")
    ap.add_argument("--merge-gap", type=float, default=3.0, help="merge segments closer than this (s)")
    ap.add_argument("--smooth", type=int, default=5, help="median-filter window (samples)")
    a = ap.parse_args()

    out = Path(a.outdir)
    dirs = clip_frame_dirs(out)
    if not dirs:
        raise SystemExit(f"no frames under {out}/frames -- run extract_frames.py first")

    rows = []
    for cd in dirs:
        frames = sorted(cd.glob("f_*.jpg"))
        if not frames:
            continue
        flags = median_smooth([frame_score(f) for f in frames], a.smooth)
        segs = segments_from_flags(flags, a.fps, a.min_seg, a.merge_gap)
        contact_sheet(frames, flags, a.fps, out / f"{cd.name}_color_sheet.png")
        for s in segs:
            rows.append([cd.name, hms(s[0]), hms(s[1]),
                         round(s[1] - s[0], 2), round(s[0], 2), round(s[1], 2)])
        print(f"{cd.name}: {len(segs)} segment(s)")

    write_segments(out / "segments_color.csv", rows)
    print(f"\n[done] {len(rows)} segments -> {out / 'segments_color.csv'}")


if __name__ == "__main__":
    main()

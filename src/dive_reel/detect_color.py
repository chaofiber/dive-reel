"""Color-heuristic underwater detection (no model, torch-free baseline).

Water absorbs red light, so underwater frames are red-starved and blue/green
dominant. Fast, but CANNOT tell turquoise water seen from ABOVE the surface
(a kayak, a clear seabed) from a true underwater shot -- use detect_clip for
that. Good as a quick first pass or a dependency-light fallback.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from .common import (
    clip_frame_dirs,
    contact_sheet,
    hms,
    median_smooth,
    segments_from_flags,
    write_segments,
)

# --- tunable thresholds -----------------------------------------------------
RED_FRAC_MAX = 0.30      # underwater: red / (r+g+b) below this ...
BLUEGREEN_MIN = 0.35     # ... AND this fraction of pixels in the cyan/blue band
STRONG_RED_MAX = 0.25    # very low red alone is enough
HUE_LO, HUE_HI = 85, 156  # cyan/green-blue band in PIL's 0-255 HSV hue scale
SAT_MIN = 40             # ignore near-gray pixels when measuring hue coverage
# ---------------------------------------------------------------------------


def _frame_score(path):
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    r, g, b = arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean()
    red_frac = r / (r + g + b + 1e-6)
    hsv = np.asarray(im.convert("HSV"))
    h, s = hsv[..., 0], hsv[..., 1]
    cov = ((h >= HUE_LO) & (h <= HUE_HI) & (s >= SAT_MIN)).mean()
    return bool((red_frac < STRONG_RED_MAX) or (red_frac < RED_FRAC_MAX and cov > BLUEGREEN_MIN))


def detect_color(out, fps=1.0, min_seg=3.0, merge_gap=3.0, smooth=5):
    out = Path(out)
    dirs = clip_frame_dirs(out)
    if not dirs:
        print(f"no frames under {out}/frames -- run `dive-reel extract` first")
        return 1
    rows = []
    for cd in dirs:
        frames = sorted(cd.glob("f_*.jpg"))
        if not frames:
            continue
        flags = median_smooth([_frame_score(f) for f in frames], smooth)
        segs = segments_from_flags(flags, fps, min_seg, merge_gap)
        contact_sheet(frames, flags, fps, out / f"{cd.name}_color_sheet.png")
        for s in segs:
            rows.append([cd.name, hms(s[0]), hms(s[1]),
                         round(s[1] - s[0], 2), round(s[0], 2), round(s[1], 2)])
        print(f"{cd.name}: {len(segs)} segment(s)")
    write_segments(out / "segments_color.csv", rows)
    print(f"[done] {len(rows)} segments -> {out / 'segments_color.csv'}")
    return 0

"""Verify a built combo: playback integrity + a per-segment content sheet.

The authoritative check is a full sequential decode (0 errors = plays cleanly
end to end). Content frames are sampled from the SOURCE clips at the manifest
timestamps -- fast-seeking a concatenated file can render spurious green frames
even when the file is perfect, so we avoid that.
"""
import csv
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from .common import resolve_source


def verify(src, out, combo="underwater_combo.mp4"):
    out = Path(out)
    combo_path = out / combo
    manifest = out / f"{combo}.manifest.csv"
    if not combo_path.exists() or not manifest.exists():
        print(f"missing {combo_path} or its manifest", file=sys.stderr)
        return 1
    man = list(csv.DictReader(open(manifest)))

    # 1. integrity -- full sequential decode
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(combo_path), "-f", "null", "-"],
                       capture_output=True, text=True)
    n_err = len([ln for ln in r.stderr.splitlines() if ln.strip()])
    print(f"integrity: {n_err} decode-error line(s)  ({'CLEAN' if n_err == 0 else 'CHECK THIS'})")
    for st in ("v:0", "a:0"):
        rr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", st, "-show_entries",
                             "stream=codec_type,duration", "-of", "default=nw=1", str(combo_path)],
                            capture_output=True, text=True)
        print("  " + rr.stdout.strip().replace("\n", "  "))

    # 2. content sheet -- sampled from source clips
    vdir = out / "verify"
    vdir.mkdir(parents=True, exist_ok=True)
    thumbs = []
    for i, m in enumerate(man):
        srcf = resolve_source(src, m["clip"])
        if srcf is None:
            continue
        t = (float(m["seg_start_s"]) + float(m["seg_end_s"])) / 2
        jp = vdir / f"seg_{i:03d}.jpg"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t}", "-i", str(srcf),
                        "-frames:v", "1", "-vf", "scale=360:-1", "-q:v", "3", str(jp)],
                       capture_output=True)
        if jp.exists():
            thumbs.append((m["clip"], Image.open(jp)))
    if not thumbs:
        print("content: no frames sampled")
        return 0
    w = max(t[1].width for t in thumbs)
    h = max(t[1].height for t in thumbs)
    cols = 6
    rows = (len(thumbs) + cols - 1) // cols
    pad, lab = 4, 16
    sheet = Image.new("RGB", (cols * (w + pad) + pad, rows * (h + pad + lab) + pad), (15, 15, 15))
    d = ImageDraw.Draw(sheet)
    for n, (clip, im) in enumerate(thumbs):
        cx = pad + (n % cols) * (w + pad)
        cy = pad + (n // cols) * (h + pad + lab)
        sheet.paste(im, (cx, cy))
        d.text((cx, cy + h + 2), clip, fill=(220, 220, 220))
    stem = Path(combo).stem
    sheet.save(vdir / f"{stem}_check.png")
    print(f"content sheet: {vdir / f'{stem}_check.png'}  ({len(thumbs)} segments)")
    return 0

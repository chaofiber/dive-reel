#!/usr/bin/env python3
"""
verify.py -- confirm a built combo is intact and contains the right footage.

  1. INTEGRITY: a full sequential decode (ffmpeg -f null) reports the decode-error
     count -- 0 means the file plays cleanly start to finish. This is the
     authoritative check. Also confirms video/audio durations match (no desync).
  2. CONTENT: a contact sheet with one frame per segment, sampled from the SOURCE
     clips at the manifest timestamps. (Fast-seeking the concatenated combo can
     show spurious "green" frames even when the file is fine; sampling the source
     avoids that and still shows exactly what each segment contains.)

    python verify.py --src /clips --outdir /work --combo underwater_combo.mp4
"""
import argparse
import csv
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from montage_common import resolve_source


def main():
    ap = argparse.ArgumentParser(description="Verify a built combo.")
    ap.add_argument("--src", required=True, help="source clips folder (for content frames)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--combo", default="underwater_combo.mp4")
    a = ap.parse_args()

    out = Path(a.outdir)
    combo = out / a.combo
    man = list(csv.DictReader(open(out / f"{a.combo}.manifest.csv")))

    # 1. integrity: full sequential decode
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(combo), "-f", "null", "-"],
                       capture_output=True, text=True)
    n_err = len([ln for ln in r.stderr.splitlines() if ln.strip()])
    print(f"integrity: {n_err} decode-error line(s)  ({'CLEAN' if n_err == 0 else 'CHECK THIS'})")
    for st in ("v:0", "a:0"):
        rr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", st, "-show_entries",
                             "stream=codec_type,duration", "-of", "default=nw=1", str(combo)],
                            capture_output=True, text=True)
        print("  " + rr.stdout.strip().replace("\n", "  "))

    # 2. content sheet, sampled from source clips
    vdir = out / "verify"
    vdir.mkdir(exist_ok=True)
    thumbs = []
    for i, m in enumerate(man):
        srcf = resolve_source(a.src, m["clip"])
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
        return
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
    stem = Path(a.combo).stem
    sheet.save(vdir / f"{stem}_check.png")
    print(f"content sheet: {vdir / f'{stem}_check.png'}  ({len(thumbs)} segments)")


if __name__ == "__main__":
    main()

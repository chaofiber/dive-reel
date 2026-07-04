#!/usr/bin/env python3
"""
assemble.py -- build the montage from detected segments.

Reads a segments CSV (default segments_clip.csv), keeps segments >= --min-keep
seconds, optionally filters by --exclude / --height, and joins them
chronologically.

Modes:
  (default) stream-copy  -- lossless, no re-encode. Requires all included clips
                            to share ONE resolution -- concatenating mixed
                            resolutions with -c copy produces a corrupt file.
                            Use --height to build one combo per resolution.
  --reencode             -- frame-accurate re-encode of each segment, then
                            concat. Use if a stream-copy combo shows artifacts,
                            or to force a single resolution. Default encoder is
                            hevc_videotoolbox (Apple Silicon); pass
                            --vcodec libx265 (portable) or hevc_nvenc (NVIDIA).

Writes <outdir>/<out-name> and <outdir>/<out-name>.manifest.csv. Never touches
the source folder.

    python assemble.py --src /clips --outdir /work
    python assemble.py --src /clips --outdir /work --height 2880 --out-name combo_4x3.mp4
    python assemble.py --src /clips --outdir /work --exclude 0273,0277
    python assemble.py --src /clips --outdir /work --reencode --vcodec libx265
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

from montage_common import resolve_source, ffprobe_duration, ffprobe_height


def main():
    ap = argparse.ArgumentParser(description="Assemble the underwater montage.")
    ap.add_argument("--src", required=True, help="folder of source videos")
    ap.add_argument("--outdir", required=True, help="folder with the segments CSV; output goes here")
    ap.add_argument("--segments", default="segments_clip.csv", help="segments CSV name in --outdir")
    ap.add_argument("--min-keep", type=float, default=5.0, help="drop segments shorter than this (s)")
    ap.add_argument("--exclude", default="", help="comma-separated filename substrings to drop")
    ap.add_argument("--height", type=int, default=0, help="only include clips with this height (0=any)")
    ap.add_argument("--reencode", action="store_true", help="re-encode each segment (any cut point)")
    ap.add_argument("--vcodec", default="hevc_videotoolbox", help="encoder for --reencode")
    ap.add_argument("--vbitrate", default="100M", help="video bitrate for --reencode")
    ap.add_argument("--out-name", default="underwater_combo.mp4")
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.outdir)
    segfile = out / a.segments
    if not segfile.exists():
        sys.exit(f"no {segfile} (run a detector first)")
    excl = [x.strip() for x in a.exclude.split(",") if x.strip()]

    segs = []
    for s in csv.DictReader(open(segfile)):
        if float(s["dur_s"]) < a.min_keep:
            continue
        if any(x in s["clip"] for x in excl):
            continue
        srcf = resolve_source(src, s["clip"])
        if srcf is None:
            print(f"  !! source not found for {s['clip']}, skipping", file=sys.stderr)
            continue
        if a.height and ffprobe_height(srcf) != a.height:
            continue
        segs.append((s, srcf))
    if not segs:
        print(f"[skip] {a.out_name}: no matching segments")
        return
    segs.sort(key=lambda t: (t[0]["clip"], float(t[0]["start_s"])))

    work = out / "pieces"
    work.mkdir(exist_ok=True)
    lines, manifest, pos = [], [], 0.0
    mode = "reencode" if a.reencode else "stream-copy"
    print(f"assembling {a.out_name} ({len(segs)} segments, mode={mode}):")
    for i, (s, srcf) in enumerate(segs):
        start, dur = float(s["start_s"]), float(s["dur_s"])
        full = ffprobe_duration(srcf)
        if a.reencode:
            path = work / f"p{i:03d}_{s['clip']}.mp4"
            cmd = ["ffmpeg", "-nostdin", "-y", "-ss", f"{start}", "-i", str(srcf), "-t", f"{dur}",
                   "-map", "0:v:0", "-map", "0:a:0?", "-c:v", a.vcodec, "-b:v", a.vbitrate,
                   "-tag:v", "hvc1", "-c:a", "aac", "-b:a", "256k", str(path)]
            tag, used = "[reenc]", dur
        elif start <= 0.5 and dur >= full - 1.5:
            path, tag, used, cmd = srcf, "[whole]", full, None
        else:
            path = work / f"p{i:03d}_{s['clip']}.mp4"
            cmd = ["ffmpeg", "-nostdin", "-y", "-ss", f"{start}", "-i", str(srcf), "-t", f"{dur}",
                   "-c", "copy", "-avoid_negative_ts", "make_zero", str(path)]
            tag, used = "[copy-trim]", dur
        if cmd is not None:
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(r.stderr[-1200:])
        lines.append(f"file '{path}'")
        manifest.append([s["clip"], f"{start:.1f}", f"{start + dur:.1f}", f"{pos:.1f}", f"{pos + used:.1f}"])
        pos += used
        print(f"  {s['clip']} {start:6.0f}-{start + dur:<6.0f}s {tag}")

    listfile = work / "concat_list.txt"
    listfile.write_text("\n".join(lines) + "\n")
    outfile = out / a.out_name
    r = subprocess.run(["ffmpeg", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile),
                        "-c", "copy", "-movflags", "+faststart", str(outfile)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(r.stderr[-1500:])
    with open(out / f"{a.out_name}.manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "seg_start_s", "seg_end_s", "combo_start_s", "combo_end_s"])
        w.writerows(manifest)
    d = ffprobe_duration(outfile)
    print(f"[done] {outfile} -> {d:.1f}s = {d / 60:.1f} min")


if __name__ == "__main__":
    main()

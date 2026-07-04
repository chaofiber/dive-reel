"""Assemble the montage from detected segments.

Stream-copy (lossless) by default -- requires one resolution across the included
clips (use `height` to build one combo per resolution). `reencode=True` does a
frame-accurate re-encode instead (any cut point, forces one resolution); the
default encoder is Apple's hevc_videotoolbox -- pass vcodec="libx265" (portable)
or "hevc_nvenc" (NVIDIA) elsewhere.
"""
import csv
import subprocess
import sys
from pathlib import Path

from .common import ffprobe_duration, ffprobe_height, resolve_source


def assemble(src, out, segments="segments_clip.csv", min_keep=5.0, exclude="",
             height=0, reencode=False, vcodec="hevc_videotoolbox", vbitrate="100M",
             out_name="underwater_combo.mp4"):
    src, out = Path(src), Path(out)
    segfile = out / segments
    if not segfile.exists():
        print(f"no {segfile} (run a detector first)", file=sys.stderr)
        return 1
    excl = [x.strip() for x in exclude.split(",") if x.strip()]

    segs = []
    for s in csv.DictReader(open(segfile)):
        if float(s["dur_s"]) < min_keep:
            continue
        if any(x in s["clip"] for x in excl):
            continue
        srcf = resolve_source(src, s["clip"])
        if srcf is None:
            print(f"  !! source not found for {s['clip']}, skipping", file=sys.stderr)
            continue
        if height and ffprobe_height(srcf) != height:
            continue
        segs.append((s, srcf))
    if not segs:
        print(f"[skip] {out_name}: no matching segments")
        return 0
    segs.sort(key=lambda t: (t[0]["clip"], float(t[0]["start_s"])))

    work = out / "pieces"
    work.mkdir(parents=True, exist_ok=True)
    lines, manifest, pos = [], [], 0.0
    mode = "reencode" if reencode else "stream-copy"
    print(f"assembling {out_name} ({len(segs)} segments, mode={mode}):")
    for i, (s, srcf) in enumerate(segs):
        start, dur = float(s["start_s"]), float(s["dur_s"])
        full = ffprobe_duration(srcf)
        if reencode:
            path = work / f"p{i:03d}_{s['clip']}.mp4"
            cmd = ["ffmpeg", "-nostdin", "-y", "-ss", f"{start}", "-i", str(srcf), "-t", f"{dur}",
                   "-map", "0:v:0", "-map", "0:a:0?", "-c:v", vcodec, "-b:v", vbitrate,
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
                print(r.stderr[-1200:], file=sys.stderr)
                return 1
        lines.append(f"file '{path}'")
        manifest.append([s["clip"], f"{start:.1f}", f"{start + dur:.1f}", f"{pos:.1f}", f"{pos + used:.1f}"])
        pos += used
        print(f"  {s['clip']} {start:6.0f}-{start + dur:<6.0f}s {tag}")

    listfile = work / "concat_list.txt"
    listfile.write_text("\n".join(lines) + "\n")
    outfile = out / out_name
    r = subprocess.run(["ffmpeg", "-nostdin", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile),
                        "-c", "copy", "-movflags", "+faststart", str(outfile)], capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-1500:], file=sys.stderr)
        return 1
    with open(out / f"{out_name}.manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip", "seg_start_s", "seg_end_s", "combo_start_s", "combo_end_s"])
        w.writerows(manifest)
    d = ffprobe_duration(outfile)
    print(f"[done] {outfile} -> {d:.1f}s = {d / 60:.1f} min")
    return 0

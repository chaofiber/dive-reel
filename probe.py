#!/usr/bin/env python3
"""
probe.py -- print codec / resolution / fps / duration for each source video.

Run this first: it tells you whether your clips share one codec/resolution
(so the combo can be stream-copied losslessly) or mix resolutions (which need
splitting or re-encoding -- see assemble.py --height / --reencode).

    python probe.py --src /path/to/clips
"""
import argparse
import json
import subprocess
import sys

from montage_common import list_videos


def main():
    ap = argparse.ArgumentParser(description="Probe source video metadata.")
    ap.add_argument("--src", required=True, help="folder of source videos")
    a = ap.parse_args()

    vids = list_videos(a.src)
    if not vids:
        print(f"no videos in {a.src}", file=sys.stderr)
        sys.exit(1)

    print(f"{'FILE':40}{'CODEC':7}{'RESOLUTION':13}{'FPS':6}{'DUR(s)':9}{'MB':8}")
    print("-" * 83)
    tot_d = tot_mb = 0.0
    codecs, res = set(), set()
    for v in vids:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,width,height,r_frame_rate:format=duration",
             "-of", "json", str(v)], capture_output=True, text=True)
        try:
            d = json.loads(r.stdout)
            s = d["streams"][0]
            dur = float(d["format"]["duration"])
            num, den = s["r_frame_rate"].split("/")
            fps = float(num) / float(den) if float(den) else 0.0
        except Exception:
            print(f"{v.name:40}(could not probe -- not a normal video?)")
            continue
        mb = v.stat().st_size / 1e6
        tot_d += dur; tot_mb += mb
        codecs.add(s["codec_name"]); res.add(f"{s['width']}x{s['height']}")
        print(f"{v.name:40}{s['codec_name']:7}{s['width']}x{s['height']:<7}{fps:<6.0f}{dur:<9.1f}{mb:<8.0f}")

    print("-" * 83)
    print(f"{len(vids)} clips | {tot_d / 60:.1f} min | {tot_mb / 1000:.1f} GB "
          f"| codecs={sorted(codecs)} | resolutions={sorted(res)}")


if __name__ == "__main__":
    main()

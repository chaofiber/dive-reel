"""Inspect source clips: codec / resolution / fps / duration."""
import json
import subprocess
import sys

from .common import list_videos


def probe(src):
    """Print a metadata table for every video in `src`. Returns an exit code."""
    vids = list_videos(src)
    if not vids:
        print(f"no videos in {src}", file=sys.stderr)
        return 1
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
        tot_d += dur
        tot_mb += mb
        codecs.add(s["codec_name"])
        res.add(f"{s['width']}x{s['height']}")
        print(f"{v.name:40}{s['codec_name']:7}{s['width']}x{s['height']:<7}{fps:<6.0f}{dur:<9.1f}{mb:<8.0f}")
    print("-" * 83)
    print(f"{len(vids)} clips | {tot_d / 60:.1f} min | {tot_mb / 1000:.1f} GB "
          f"| codecs={sorted(codecs)} | resolutions={sorted(res)}")
    return 0

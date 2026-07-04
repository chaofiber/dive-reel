#!/usr/bin/env bash
# End-to-end example.
#   bash run_example.sh /path/to/clips /path/to/work
# Defaults are placeholders -- edit them or pass as arguments.
set -euo pipefail

SRC="${1:-/path/to/your/clips}"
OUT="${2:-./work}"

echo "== probe =="
python probe.py --src "$SRC"

echo "== extract frames (1 fps) =="
python extract_frames.py --src "$SRC" --outdir "$OUT"

echo "== detect underwater (CLIP) =="
python detect_clip.py --outdir "$OUT" --thresh 0.9
# no torch? use the color baseline instead:
#   python detect_color.py --outdir "$OUT"
#   (and pass --segments segments_color.csv to assemble.py below)

echo "== assemble (lossless) =="
python assemble.py --src "$SRC" --outdir "$OUT"

echo "== verify =="
python verify.py --src "$SRC" --outdir "$OUT"

echo "done -> $OUT/underwater_combo.mp4"

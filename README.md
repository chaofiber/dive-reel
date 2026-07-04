# dive-reel

Automatically extract the **underwater** parts of action-cam footage (DJI Osmo,
GoPro, …) and stitch them into one montage — skipping everything shot above the
surface (kayaking, boat, beach, walking around).

Built for travel/snorkel days where clips freely mix above- and below-water
shots. Detection is a small **CLIP zero-shot** classifier; assembly is
**lossless** (ffmpeg stream-copy) wherever possible.

## Why not just detect by color?

Water absorbs red light, so underwater footage is blue/green-shifted — you'd
think a color test would nail it. It doesn't: **turquoise water appears both
above and below the surface** (paddling over a clear seabed, gliding through a
sea cave). A color heuristic flags those above-water shots as "underwater," and
also misses shallow sunlit dives that aren't very blue.

The above/below-surface distinction is *semantic*, not chromatic — so this uses
**CLIP** to classify each frame as *"an underwater photo"* vs *"a photo above the
water."* That cleanly separates snorkeling from kayaking-over-turquoise-water.
The color heuristic is still included (`detect_color.py`) as a fast, torch-free
baseline.

## Pipeline

```
probe.py           inspect clips (codec / resolution / fps / duration)
      │
extract_frames.py  1 downscaled frame/sec  ->  <outdir>/frames/<clip>/
      │
detect_clip.py     CLIP: P(underwater)/frame -> smooth -> segments_clip.csv
 (or detect_color.py, no model)               + contact sheets to review
      │
assemble.py        cut + concat the segments -> underwater_combo.mp4 (lossless)
      │
verify.py          full-decode integrity check + per-segment content sheet
```

## Requirements

- **ffmpeg / ffprobe** on your PATH (`brew install ffmpeg`, `apt install ffmpeg`, …)
- **Python 3.9+**
- Core: `pip install -r requirements.txt` (numpy, pillow)
- For CLIP detection: `pip install -r requirements-clip.txt` (torch, transformers).
  Auto-selects CUDA / Apple MPS / CPU. First run downloads ~350 MB of weights.

`detect_color.py` needs only the core deps.

## Usage

```bash
SRC=/path/to/your/clips
OUT=/path/to/work          # a scratch folder, NOT your source folder

python probe.py          --src "$SRC"
python extract_frames.py --src "$SRC" --outdir "$OUT"
python detect_clip.py    --outdir "$OUT" --thresh 0.9
# eyeball the *_clip_sheet.png contact sheets (green border = kept), then:
python assemble.py       --src "$SRC" --outdir "$OUT"
python verify.py         --src "$SRC" --outdir "$OUT"
# -> $OUT/underwater_combo.mp4
```

Or edit the paths at the top of `run_example.sh` and run the whole thing.

### Tuning

- **`--thresh`** (detect_clip): higher = stricter. `0.9` keeps only confident
  underwater; lower toward `~0.6` if it misses footage. Re-tune instantly without
  re-running the model: `detect_clip.py --outdir "$OUT" --thresh 0.8 --from-scores`.
- **`--exclude a,b`** (assemble): drop clips by filename substring — for the odd
  false positive you spot in a contact sheet.
- **`--min-keep`** (assemble): ignore underwater blips shorter than N seconds.

## Mixed resolutions

Lossless stream-copy needs **one resolution** across the included clips, but
action cams sometimes switch modes mid-day (e.g. 16:9 `3840×2160` and 4:3
`3840×2880`). `probe.py` shows the mix. Build one combo per resolution:

```bash
python assemble.py --src "$SRC" --outdir "$OUT" --height 2160 --out-name combo_16x9.mp4
python assemble.py --src "$SRC" --outdir "$OUT" --height 2880 --out-name combo_4x3.mp4
```

Or merge everything into one file with `--reencode` (frame-accurate, near-lossless
at 100 Mbps). Default encoder is Apple's `hevc_videotoolbox`; use
`--vcodec libx265` (portable) or `--vcodec hevc_nvenc` (NVIDIA) elsewhere.

## Notes

- **Nothing is written to your source folder** — all output lands under `--outdir`.
- Trust `verify.py`'s **full-decode error count**, not a scrubbed single frame:
  fast-seeking a concatenated file can render spurious green frames even when the
  file is perfect.
- Extracted frames are cached, so re-running detection is cheap.

## License

MIT — see [LICENSE](LICENSE).

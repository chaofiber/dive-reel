# dive-reel

Extract the **underwater** parts of action-cam footage (DJI Osmo, GoPro, …) and
stitch them into one montage — automatically skipping everything shot above the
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

The above/below-surface distinction is *semantic*, not chromatic — so dive-reel
uses **CLIP** to classify each frame as *"an underwater photo"* vs *"a photo
above the water."* That cleanly separates snorkeling from
kayaking-over-turquoise-water. A fast, torch-free color baseline
(`--method color`) is included too.

## Install

Requires **ffmpeg / ffprobe** on your PATH (`brew install ffmpeg`,
`apt install ffmpeg`, …) and **Python 3.9+**.

```bash
pip install "git+https://github.com/chaofiber/dive-reel.git"                    # core
pip install "dive-reel[clip] @ git+https://github.com/chaofiber/dive-reel.git"  # + CLIP detector
```

The `[clip]` extra pulls in PyTorch + Transformers (auto-selects CUDA / Apple
MPS / CPU; first run downloads ~350 MB of weights). Without it you can still use
`--method color`.

## Quick start

```bash
dive-reel run --src /path/to/clips --out ./work
# -> ./work/underwater_combo.mp4
```

`run` chains the whole pipeline. Or drive the steps yourself:

```bash
dive-reel probe    --src /clips                  # inspect codec / resolution / fps
dive-reel extract  --src /clips --out ./work     # 1 fps thumbnails (cached)
dive-reel detect   --out ./work --thresh 0.9     # CLIP -> segments_clip.csv
#   eyeball the ./work/*_clip_sheet.png sheets (green border = kept), then
dive-reel assemble --src /clips --out ./work     # lossless combo
dive-reel verify   --src /clips --out ./work     # integrity + content sheet
```

## Commands

| command | what it does |
|---------|--------------|
| `probe`    | codec / resolution / fps / duration per clip |
| `extract`  | sample 1 fps frames to `<out>/frames/<clip>/` (cached) |
| `detect`   | flag underwater frames → `segments_*.csv` + contact sheets (`--method clip\|color`) |
| `assemble` | cut + concat the segments → `underwater_combo.mp4` |
| `verify`   | full-decode integrity check + per-segment content sheet |
| `run`      | extract → detect → assemble → verify |

Run `dive-reel <command> --help` for all options.

### Tuning

- **`--thresh`** (detect): higher = stricter. `0.9` keeps only confident
  underwater; lower toward `~0.6` if it misses footage. Re-tune instantly with
  no model reload: `dive-reel detect --out ./work --thresh 0.8 --from-scores`.
- **`--exclude a,b`** (assemble): drop clips by filename substring — for the odd
  false positive you spot in a contact sheet.
- **`--min-keep`** (assemble): ignore underwater blips shorter than N seconds.

### Mixed resolutions

Lossless stream-copy needs **one resolution** across the included clips, but
action cams sometimes switch modes mid-day (e.g. 16:9 `3840×2160` and 4:3
`3840×2880`). `dive-reel probe` shows the mix. Build one combo per resolution:

```bash
dive-reel assemble --src /clips --out ./work --height 2160 --out-name combo_16x9.mp4
dive-reel assemble --src /clips --out ./work --height 2880 --out-name combo_4x3.mp4
```

Or merge everything with `--reencode` (frame-accurate, near-lossless at
100 Mbps). Default encoder is Apple's `hevc_videotoolbox`; use
`--vcodec libx265` (portable) or `--vcodec hevc_nvenc` (NVIDIA) elsewhere.

## Python API

Every command is also a function:

```python
from dive_reel import extract_frames, detect_clip, assemble, verify

extract_frames("/clips", "./work")
detect_clip("./work", thresh=0.9)
assemble("/clips", "./work")
verify("/clips", "./work")
```

## Notes

- **Nothing is written to your source folder** — all output lands under `--out`.
- Trust `verify`'s **full-decode error count**, not a scrubbed single frame:
  fast-seeking a concatenated file can render spurious green frames even when the
  file is perfect.
- Extracted frames are cached, so re-running detection is cheap.

## Development

```bash
git clone https://github.com/chaofiber/dive-reel && cd dive-reel
pip install -e ".[dev]"
pytest && ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).

#!/usr/bin/env python3
"""
detect_clip.py -- underwater detection via CLIP zero-shot classification.

Compares each extracted frame to a set of "underwater" vs "above-water" text
prompts using OpenAI CLIP, and returns P(underwater) per frame. Because it keys
on scene content rather than color, it correctly rejects turquoise water shot
from ABOVE the surface (kayaking, clear seabed) that fools the color heuristic,
while keeping true below-surface footage.

Reads <outdir>/frames/<clip>/ (run extract_frames.py first). Writes
segments_clip.csv, per-clip contact sheets (green border = flagged), and
per-frame probability CSVs. Re-threshold instantly with --from-scores.

Needs torch + transformers (pip install -r requirements-clip.txt). First run
downloads CLIP weights (~350 MB) to the HuggingFace cache; later runs are
offline. Auto-selects CUDA / Apple MPS / CPU.

    python detect_clip.py --outdir /path/to/work --thresh 0.9
    python detect_clip.py --outdir /path/to/work --thresh 0.8 --from-scores  # instant re-tune
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from montage_common import (clip_frame_dirs, median_smooth, segments_from_flags,
                            hms, contact_sheet, write_segments)

MODEL = "openai/clip-vit-base-patch32"
UW_PROMPTS = [
    "an underwater photo",
    "a photo taken underwater while snorkeling",
    "underwater view of the sea floor with rocks and fish",
    "the view below the surface of the ocean",
    "a scuba diving underwater scene",
]
LAND_PROMPTS = [
    "a photo taken above the water",
    "a photo of the sky and horizon over the sea",
    "a photo on a boat or on the beach",
    "a photo of people out of the water on land",
    "an ordinary outdoor photo above water",
]
BATCH = 64


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def class_embeddings(model, processor, device):
    """Return a (2, D) tensor: normalized mean text embedding for [underwater, land]."""
    prompts = UW_PROMPTS + LAND_PROMPTS
    inp = processor(text=prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        emb = model.get_text_features(**inp)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    cls = torch.stack([emb[:len(UW_PROMPTS)].mean(0), emb[len(UW_PROMPTS):].mean(0)])
    return cls / cls.norm(dim=-1, keepdim=True)


def score_frames(frames, model, processor, cls_emb, device):
    """P(underwater) per frame."""
    scale = model.logit_scale.exp()
    probs = []
    for i in range(0, len(frames), BATCH):
        batch = [Image.open(f).convert("RGB") for f in frames[i:i + BATCH]]
        inp = processor(images=batch, return_tensors="pt").to(device)
        with torch.no_grad():
            img = model.get_image_features(**inp)
        img = img / img.norm(dim=-1, keepdim=True)
        logits = (img @ cls_emb.T) * scale
        probs.extend(logits.softmax(dim=-1)[:, 0].cpu().tolist())
    return probs


def main():
    ap = argparse.ArgumentParser(description="CLIP zero-shot underwater detection.")
    ap.add_argument("--outdir", required=True, help="folder with frames/ and outputs")
    ap.add_argument("--fps", type=float, default=1.0, help="fps used at extraction time")
    ap.add_argument("--thresh", type=float, default=0.9, help="P(underwater) cutoff (default 0.9)")
    ap.add_argument("--model", default=MODEL, help="HuggingFace CLIP model id")
    ap.add_argument("--min-seg", type=float, default=3.0)
    ap.add_argument("--merge-gap", type=float, default=3.0)
    ap.add_argument("--smooth", type=int, default=5)
    ap.add_argument("--only", default=None, help="only clips whose name contains this substring")
    ap.add_argument("--from-scores", action="store_true",
                    help="reuse saved *_clip_scores.csv (skip the model; instant re-threshold)")
    a = ap.parse_args()

    out = Path(a.outdir)
    dirs = clip_frame_dirs(out)
    if a.only:
        dirs = [d for d in dirs if a.only in d.name]
    if not dirs:
        raise SystemExit(f"no frames under {out}/frames -- run extract_frames.py first")

    if not a.from_scores:
        device = pick_device()
        print(f"[clip] loading {a.model} on {device} ...")
        model = CLIPModel.from_pretrained(a.model).to(device).eval()
        processor = CLIPProcessor.from_pretrained(a.model)
        cls_emb = class_embeddings(model, processor, device)

    rows = []
    for cd in dirs:
        frames = sorted(cd.glob("f_*.jpg"))
        if not frames:
            continue
        if a.from_scores:
            sf = out / f"{cd.name}_clip_scores.csv"
            p_uw = [float(r["p_underwater"]) for r in csv.DictReader(open(sf))]
        else:
            p_uw = score_frames(frames, model, processor, cls_emb, device)
        flags = median_smooth([p >= a.thresh for p in p_uw], a.smooth)
        segs = segments_from_flags(flags, a.fps, a.min_seg, a.merge_gap)
        contact_sheet(frames, flags, a.fps, out / f"{cd.name}_clip_sheet.png")
        with open(out / f"{cd.name}_clip_scores.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "p_underwater", "uw"])
            for i, p in enumerate(p_uw):
                w.writerow([round(i / a.fps, 1), round(p, 4), int(flags[i])])
        for s in segs:
            rows.append([cd.name, hms(s[0]), hms(s[1]),
                         round(s[1] - s[0], 2), round(s[0], 2), round(s[1], 2)])
        print(f"[clip] {cd.name}: {len(segs)} segment(s), {int(sum(flags))}/{len(flags)} frames underwater")

    write_segments(out / "segments_clip.csv", rows)
    print(f"\n[done] {len(rows)} segments -> {out / 'segments_clip.csv'}")


if __name__ == "__main__":
    main()

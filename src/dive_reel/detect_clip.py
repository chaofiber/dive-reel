"""CLIP zero-shot underwater detection (recommended).

Classifies each frame as underwater vs above-water by comparing it to text
prompts with OpenAI CLIP. Because it keys on scene content rather than color, it
correctly rejects turquoise water shot from ABOVE the surface (kayaking, clear
seabed) that fools the color heuristic, while keeping true below-surface footage.

torch + transformers are imported lazily, so the package installs and runs
(probe/extract/color/assemble/verify) without them. Install the extra with
`pip install 'dive-reel[clip]'`. Auto-selects CUDA / Apple MPS / CPU.
"""
import csv
from pathlib import Path

from PIL import Image

from .common import (
    clip_frame_dirs,
    contact_sheet,
    hms,
    median_smooth,
    segments_from_flags,
    write_segments,
)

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


def _load_backend():
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as e:
        raise SystemExit(
            "CLIP detection needs PyTorch + Transformers. Install the extra:\n"
            "    pip install 'dive-reel[clip]'\n"
            "or use the torch-free baseline:  dive-reel detect --method color"
        ) from e
    return torch, CLIPModel, CLIPProcessor


def _pick_device(torch):
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _class_embeddings(torch, model, processor, device):
    prompts = UW_PROMPTS + LAND_PROMPTS
    inp = processor(text=prompts, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        emb = model.get_text_features(**inp)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    cls = torch.stack([emb[:len(UW_PROMPTS)].mean(0), emb[len(UW_PROMPTS):].mean(0)])
    return cls / cls.norm(dim=-1, keepdim=True)


def _score_frames(torch, frames, model, processor, cls_emb, device):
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


def detect_clip(out, thresh=0.9, model=MODEL, fps=1.0, min_seg=3.0, merge_gap=3.0,
                smooth=5, only=None, from_scores=False):
    out = Path(out)
    dirs = clip_frame_dirs(out)
    if only:
        dirs = [d for d in dirs if only in d.name]
    if not dirs:
        print(f"no frames under {out}/frames -- run `dive-reel extract` first")
        return 1

    backend = None
    if not from_scores:
        torch, CLIPModel, CLIPProcessor = _load_backend()
        device = _pick_device(torch)
        print(f"[clip] loading {model} on {device} ...")
        net = CLIPModel.from_pretrained(model).to(device).eval()
        processor = CLIPProcessor.from_pretrained(model)
        cls_emb = _class_embeddings(torch, net, processor, device)
        backend = (torch, net, processor, cls_emb, device)

    rows = []
    for cd in dirs:
        frames = sorted(cd.glob("f_*.jpg"))
        if not frames:
            continue
        if from_scores:
            sf = out / f"{cd.name}_clip_scores.csv"
            p_uw = [float(r["p_underwater"]) for r in csv.DictReader(open(sf))]
        else:
            torch, net, processor, cls_emb, device = backend
            p_uw = _score_frames(torch, frames, net, processor, cls_emb, device)
        flags = median_smooth([p >= thresh for p in p_uw], smooth)
        segs = segments_from_flags(flags, fps, min_seg, merge_gap)
        contact_sheet(frames, flags, fps, out / f"{cd.name}_clip_sheet.png")
        with open(out / f"{cd.name}_clip_scores.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "p_underwater", "uw"])
            for i, p in enumerate(p_uw):
                w.writerow([round(i / fps, 1), round(p, 4), int(flags[i])])
        for s in segs:
            rows.append([cd.name, hms(s[0]), hms(s[1]),
                         round(s[1] - s[0], 2), round(s[0], 2), round(s[1], 2)])
        print(f"[clip] {cd.name}: {len(segs)} segment(s), {int(sum(flags))}/{len(flags)} frames underwater")

    write_segments(out / "segments_clip.csv", rows)
    print(f"[done] {len(rows)} segments -> {out / 'segments_clip.csv'}")
    return 0

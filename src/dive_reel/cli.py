"""Command-line interface: `dive-reel <command> ...`."""
import argparse

from . import __version__


def _build_parser():
    p = argparse.ArgumentParser(
        prog="dive-reel",
        description="Extract the underwater parts of action-cam footage and build a montage.")
    p.add_argument("--version", action="version", version=f"dive-reel {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("probe", help="inspect source clips (codec/resolution/fps/duration)")
    sp.add_argument("-s", "--src", required=True, help="folder of source videos")

    se = sub.add_parser("extract", help="sample 1 fps thumbnails for detection")
    se.add_argument("-s", "--src", required=True)
    se.add_argument("-o", "--out", required=True, help="work/output folder")
    se.add_argument("--fps", type=float, default=1.0)
    se.add_argument("--width", type=int, default=320)
    se.add_argument("--force", action="store_true", help="re-extract even if cached")

    sd = sub.add_parser("detect", help="detect underwater segments")
    sd.add_argument("-o", "--out", required=True)
    sd.add_argument("--method", choices=["clip", "color"], default="clip",
                    help="clip = CLIP zero-shot (recommended); color = torch-free baseline")
    sd.add_argument("--thresh", type=float, default=0.9, help="[clip] P(underwater) cutoff")
    sd.add_argument("--model", default=None, help="[clip] HuggingFace CLIP model id")
    sd.add_argument("--from-scores", action="store_true",
                    help="[clip] reuse saved scores; instant re-threshold, no model")
    sd.add_argument("--only", default=None, help="[clip] only clips whose name contains this")
    sd.add_argument("--fps", type=float, default=1.0)
    sd.add_argument("--min-seg", type=float, default=3.0)
    sd.add_argument("--merge-gap", type=float, default=3.0)
    sd.add_argument("--smooth", type=int, default=5)

    sa = sub.add_parser("assemble", help="cut + concat the segments into a combo")
    sa.add_argument("-s", "--src", required=True)
    sa.add_argument("-o", "--out", required=True)
    sa.add_argument("--segments", default="segments_clip.csv")
    sa.add_argument("--min-keep", type=float, default=5.0)
    sa.add_argument("--exclude", default="", help="comma-separated filename substrings to drop")
    sa.add_argument("--height", type=int, default=0, help="only clips with this height (split mixed-res)")
    sa.add_argument("--reencode", action="store_true")
    sa.add_argument("--vcodec", default="hevc_videotoolbox")
    sa.add_argument("--vbitrate", default="100M")
    sa.add_argument("--out-name", default="underwater_combo.mp4")

    sv = sub.add_parser("verify", help="check combo integrity + content")
    sv.add_argument("-s", "--src", required=True)
    sv.add_argument("-o", "--out", required=True)
    sv.add_argument("--combo", default="underwater_combo.mp4")

    sr = sub.add_parser("run", help="full pipeline: extract -> detect -> assemble -> verify")
    sr.add_argument("-s", "--src", required=True)
    sr.add_argument("-o", "--out", required=True)
    sr.add_argument("--method", choices=["clip", "color"], default="clip")
    sr.add_argument("--thresh", type=float, default=0.9)
    sr.add_argument("--fps", type=float, default=1.0)
    sr.add_argument("--min-keep", type=float, default=5.0)
    sr.add_argument("--reencode", action="store_true")
    return p


def _run_pipeline(a):
    # import the functions directly from their submodules (the package also
    # re-exports these names, which would shadow the module objects)
    from .assemble import assemble
    from .detect_clip import detect_clip
    from .detect_color import detect_color
    from .frames import extract_frames
    from .verify import verify

    rc = extract_frames(a.src, a.out, fps=a.fps)
    if rc:
        return rc
    if a.method == "color":
        detect_color(a.out, fps=a.fps)
        segments = "segments_color.csv"
    else:
        detect_clip(a.out, thresh=a.thresh, fps=a.fps)
        segments = "segments_clip.csv"
    rc = assemble(a.src, a.out, segments=segments, min_keep=a.min_keep, reencode=a.reencode)
    if rc:
        return rc
    return verify(a.src, a.out)


def main(argv=None):
    a = _build_parser().parse_args(argv)
    if a.cmd == "probe":
        from .probe import probe
        return probe(a.src)
    if a.cmd == "extract":
        from .frames import extract_frames
        return extract_frames(a.src, a.out, fps=a.fps, width=a.width, force=a.force)
    if a.cmd == "detect":
        if a.method == "color":
            from .detect_color import detect_color
            return detect_color(a.out, fps=a.fps, min_seg=a.min_seg, merge_gap=a.merge_gap, smooth=a.smooth)
        from .detect_clip import MODEL, detect_clip
        return detect_clip(a.out, thresh=a.thresh, model=a.model or MODEL, fps=a.fps,
                           min_seg=a.min_seg, merge_gap=a.merge_gap, smooth=a.smooth,
                           only=a.only, from_scores=a.from_scores)
    if a.cmd == "assemble":
        from .assemble import assemble
        return assemble(a.src, a.out, segments=a.segments, min_keep=a.min_keep, exclude=a.exclude,
                        height=a.height, reencode=a.reencode, vcodec=a.vcodec, vbitrate=a.vbitrate,
                        out_name=a.out_name)
    if a.cmd == "verify":
        from .verify import verify
        return verify(a.src, a.out, combo=a.combo)
    if a.cmd == "run":
        return _run_pipeline(a)
    return 1


if __name__ == "__main__":
    import sys
    sys.exit(main())

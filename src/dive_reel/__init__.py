"""dive-reel: extract underwater segments from action-cam footage and build a montage.

Public API mirrors the CLI subcommands:

    from dive_reel import extract_frames, detect_clip, detect_color, assemble, verify, probe
"""
from .assemble import assemble
from .detect_clip import detect_clip
from .detect_color import detect_color
from .frames import extract_frames
from .probe import probe
from .verify import verify

__version__ = "0.1.0"

__all__ = [
    "probe",
    "extract_frames",
    "detect_clip",
    "detect_color",
    "assemble",
    "verify",
    "__version__",
]

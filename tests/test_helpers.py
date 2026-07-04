"""Unit tests for the pure helpers (no ffmpeg / torch needed)."""
from dive_reel.common import hms, median_smooth, segments_from_flags


def test_hms():
    assert hms(0) == "00:00:00.00"
    assert hms(3661.5) == "01:01:01.50"


def test_median_smooth_removes_singletons():
    flags = [False, True, False, True, True, True, False]
    out = median_smooth(flags, 3)
    assert len(out) == len(flags)
    assert bool(out[1]) is False   # an isolated True is smoothed away
    assert bool(out[4]) is True    # the middle of a run stays True


def test_segments_basic():
    flags = [False] * 2 + [True] * 5 + [False] * 3
    segs = segments_from_flags(flags, fps=1.0, min_seg=3, merge_gap=1)
    assert segs == [[2.0, 7.0]]


def test_segments_drops_short():
    flags = [True, True, False, False]  # only a 2 s run
    assert segments_from_flags(flags, 1.0, min_seg=3, merge_gap=1) == []


def test_segments_merges_close():
    flags = [True, True, False, True, True]  # two runs, 1 s apart
    segs = segments_from_flags(flags, 1.0, min_seg=1, merge_gap=2)
    assert segs == [[0.0, 5.0]]

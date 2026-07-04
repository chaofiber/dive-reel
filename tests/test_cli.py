"""Smoke tests for the CLI wiring (no ffmpeg / torch needed)."""
import subprocess
import sys


def _run(*args):
    return subprocess.run([sys.executable, "-m", "dive_reel", *args],
                          capture_output=True, text=True)


def test_top_help():
    r = _run("--help")
    assert r.returncode == 0
    assert "dive-reel" in r.stdout


def test_version():
    r = _run("--version")
    assert r.returncode == 0
    assert r.stdout.strip()


def test_subcommand_help():
    for cmd in ["probe", "extract", "detect", "assemble", "verify", "run"]:
        r = _run(cmd, "--help")
        assert r.returncode == 0, f"{cmd} --help failed: {r.stderr}"

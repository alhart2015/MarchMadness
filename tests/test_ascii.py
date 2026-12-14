"""Every tracked text file outside output/ and data/ is ASCII.

Windows consoles use cp1252 and crash on non-ASCII print() output, so the
repo is ASCII-only (CLAUDE.md). output/ (generated artifacts) and data/
(raw inputs) are exempt.
"""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXEMPT = ("output/", "data/")


def _tracked_text_files():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    for rel in out.stdout.splitlines():
        if rel.startswith(EXEMPT):
            continue
        path = ROOT / rel
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\0" in raw[:8000]:  # binary
            continue
        yield rel, raw


def test_tracked_text_files_are_ascii():
    bad = []
    for rel, raw in _tracked_text_files():
        for lineno, line in enumerate(raw.splitlines(), 1):
            if any(b > 127 for b in line):
                bad.append(f"{rel}:{lineno}")
                break
    assert not bad, "non-ASCII characters (first offending line per file):\n" + "\n".join(bad)

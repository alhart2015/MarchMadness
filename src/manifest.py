"""What produced a forecast: written beside its pairwise.csv as
manifest.json, and checked by whatever reads that forecast (#88)."""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from src.config import ROOT
from src.models.stage1 import MODEL_VERSION

NAME = "manifest.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit() -> str:
    """HEAD, with '+changes' if tracked files differ from it; 'unknown' without git."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "HEAD") + ("+changes" if git("status", "--porcelain", "-uno") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_manifest(pairwise: Path, season: int, **details) -> dict:
    """Describe the forecast in `pairwise` (already written)."""
    m = {"season": season, "model": MODEL_VERSION, "commit": git_commit(),
         "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "pairwise_sha256": _sha256(pairwise), **details}
    (Path(pairwise).parent / NAME).write_text(json.dumps(m, indent=2) + "\n")
    return m


def read_manifest(pairwise: Path, season: int) -> dict | None:
    """The manifest beside `pairwise`; None without one. Raises if it
    describes another file, season or model version than today's."""
    path = Path(pairwise).parent / NAME
    if not path.exists():
        return None
    m = json.loads(path.read_text())
    if m["pairwise_sha256"] != _sha256(pairwise):
        raise ValueError(f"{path} does not describe {pairwise}: the file changed since; rerun src.predict_season")
    for key, want in (("season", season), ("model", MODEL_VERSION)):
        if m[key] != want:
            raise ValueError(f"{pairwise} has {key} {m[key]}, expected {want}; rerun src.predict_season")
    return m

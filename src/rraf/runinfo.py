"""Provenance saved next to every result."""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


CODE_PATHS = ("src", "scripts", "configs", "tests", "pyproject.toml", "uv.lock")


def run_info(root: Path, inputs: list[Path]) -> dict:
    code = sorted([*root.glob("src/**/*.py"), *root.glob("scripts/*.py"), *root.glob("configs/*.yaml")])
    git = subprocess.run(["git", "-C", str(root), "rev-parse", "--verify", "-q", "HEAD"], capture_output=True, text=True)
    inside = subprocess.run(["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True)
    # Dirty means uncommitted changes to code, configs or the environment lock. Result files are left out:
    # every pipeline step writes them, so including them would flag every step after the first.
    dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", *CODE_PATHS],
                           capture_output=True, text=True)
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": sys.argv,
        "git_commit": git.stdout.strip() or ("NO_COMMIT" if inside.returncode == 0 else "NO_GIT_REPOSITORY"),
        "git_dirty": bool(dirty.stdout.strip()) if inside.returncode == 0 else None,
        "code_sha256": {str(p.relative_to(root)): sha256(p) for p in code},
        "input_sha256": {str(p.relative_to(root)): sha256(p) for p in inputs},
        "packages": {p: version(p) for p in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "wfdb")},
        "python": platform.python_version(), "platform": platform.platform(), "backend": "CPU",
    }

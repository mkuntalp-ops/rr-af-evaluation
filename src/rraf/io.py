"""Read beat and rhythm annotations of AFDB and LTAFDB (no waveforms are used)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

# WFDB beat codes. Everything else ('+', '"', '|', '~', 'x', '[', ']', 'T') is not a beat.
BEAT_SYMBOLS = frozenset("NLRBAaJSVrFejnE/fQ?!")
# Normally conducted beats: sinus/AF beats, including bundle-branch-block morphology (MITDB uses
# L, R, B; AFDB and LTAFDB do not, so adding them changes nothing there).
NORMAL_SYMBOLS = frozenset("NLRB")
ECTOPIC_SYMBOLS = frozenset("AaJSVFejE")


@dataclass(frozen=True)
class Record:
    db: str
    name: str
    fs: float
    beat_source: str
    ann_sample: np.ndarray  # every annotation of the beat file, including non-beats
    ann_symbol: np.ndarray
    rhythm_sample: np.ndarray
    rhythm_label: np.ndarray

    @property
    def key(self) -> str:
        return f"{self.db.upper()}:{self.name}"


def record_names(root: Path, db: str) -> list[str]:
    return (Path(root) / db / "RECORDS").read_text().split()


def load_record(root: Path, db: str, name: str, beat_source: str, default_rhythm: str | None = None) -> Record:
    """Load beats from `<name>.<beat_source>` and rhythm labels from `<name>.atr`.

    beat_source 'qrsc+qrs' uses the corrected AFDB beats where they exist, otherwise .qrs.
    default_rhythm labels the whole record when it has no rhythm annotations (NSRDB: 'N').
    """
    stem = Path(root) / db / name
    ext = beat_source
    if beat_source == "qrsc+qrs":
        ext = "qrsc" if stem.with_name(name + ".qrsc").exists() else "qrs"
    beats = wfdb.read_annotations(str(stem), annotator=ext)
    atr = wfdb.read_annotations(str(stem), annotator="atr")
    rhythm = [
        (s, aux.strip("\x00 ")[1:])
        for s, sym, aux in zip(atr.sample, atr.symbol, atr.aux_note)
        if sym == "+" and aux.strip("\x00 ").startswith("(")
    ]
    if not rhythm and default_rhythm:
        rhythm = [(0, default_rhythm)]
    if not rhythm:
        raise ValueError(f"{db}/{name}: no rhythm annotations")
    fs = float(beats.fs or atr.fs)
    return Record(
        db, name, fs, ext,
        np.asarray(beats.sample, dtype=np.int64), np.asarray(beats.symbol, dtype="U1"),
        np.array([r[0] for r in rhythm], dtype=np.int64), np.array([r[1] for r in rhythm]),
    )


def rhythm_at(rec: Record, samples: np.ndarray) -> np.ndarray:
    """Rhythm label in force at each sample ('' before the first rhythm annotation)."""
    idx = np.searchsorted(rec.rhythm_sample, samples, side="right") - 1
    out = np.full(len(samples), "", dtype=rec.rhythm_label.dtype)
    out[idx >= 0] = rec.rhythm_label[idx[idx >= 0]]
    return out

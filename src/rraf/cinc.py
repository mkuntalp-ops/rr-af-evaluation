"""CinC 2017: beats detected from the single-lead waveform (no reference beats exist)."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from wfdb import processing

from .io import Record

LABELS = {"A": "AFIB", "N": "N", "O": "O", "~": "NOISY"}


def read_labels(path: Path) -> pd.Series:
    ref = pd.read_csv(path, header=None, names=["record", "label"])
    ref["record"] = ref.record.str.split("/").str[-1]
    return ref.set_index("record").label.map(LABELS)


def agreement(a: np.ndarray, b: np.ndarray, tol: int) -> float:
    """Share of beats on which two detectors agree within tol samples (1 = identical)."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    near = np.abs(a[:, None] - b[None, :]).min(axis=1) <= tol
    return float(near.sum() / max(len(a), len(b)))


def detect(root: Path, name: str, label: str) -> tuple[Record, float, float]:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "rdrecord is deprecated", DeprecationWarning)
        rec = wfdb.rdrecord(str(Path(root) / name))
    x, fs = rec.p_signal[:, 0], rec.fs
    xq = np.asarray(processing.xqrs_detect(x, fs, verbose=False), dtype=np.int64)
    gq = np.asarray(processing.gqrs_detect(x, fs), dtype=np.int64)
    r = Record("cinc2017", name, float(fs), "xqrs", np.sort(xq), np.full(len(xq), "N", dtype="U1"),
               np.array([0], dtype=np.int64), np.array([label]))
    return r, agreement(xq, gq, int(0.15 * fs)), len(x) / fs

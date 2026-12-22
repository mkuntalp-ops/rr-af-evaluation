"""Window-level feature tables for any WFDB database or for detected beats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import window_features
from .io import ECTOPIC_SYMBOLS, Record, load_record
from .rr import build_rr, window

# Databases whose .atr file holds reference beats (used to count ectopic beats per window).
ATR_BEATS = {"ltafdb", "mitdb", "nsrdb"}
# MITDB records 201 and 202 come from the same subject.
SAME_SUBJECT = {"MITDB:202": "MITDB:201"}


def record_table(rec: Record, rule: str, wcfg: dict, ectopic_times_s: np.ndarray | None = None,
                 duration_s: float | None = None, keep_rr: bool = False) -> pd.DataFrame:
    s = build_rr(rec, rule, wcfg["rr_min"], wcfg["rr_max"])
    if len(s.rr) == 0:
        return pd.DataFrame()
    w = window(s, wcfg["length_s"], wcfg["min_rr"], duration_s)
    if len(w.index) == 0:
        return pd.DataFrame()
    cum = {lab: np.concatenate([[0], np.cumsum(s.rhythm == lab)]) for lab in np.unique(s.rhythm)}
    ect = None
    if ectopic_times_s is not None:
        ect = np.bincount((ectopic_times_s // wcfg["length_s"]).astype(int), minlength=w.index.max() + 1)
    rows = []
    for i, a, b, frac in zip(w.index, w.start, w.stop, w.af_fraction):
        rhythm = {lab: (c[b] - c[a]) / (b - a) for lab, c in cum.items() if c[b] > c[a]}
        row = {
            "record": rec.key, "subject": SAME_SUBJECT.get(rec.key, rec.key), "db": rec.db, "window": i,
            "n_rr": b - a, "af_fraction": frac, "main_rhythm": max(rhythm, key=rhythm.get),
            "afl_fraction": rhythm.get("AFL", 0.0), "j_fraction": rhythm.get("J", 0.0),
            "n_ectopic_ref": ect[i] if ect is not None and i < len(ect) else np.nan,
            **window_features(s.t_end[a:b], s.rr[a:b]),
        }
        if keep_rr:
            row["rr"] = s.rr[a:b].astype("f4")
        rows.append(row)
    return pd.DataFrame(rows)


def wfdb_record_table(root: Path, db: str, name: str, source: str, rule: str, wcfg: dict,
                      default_rhythm: str | None = None, keep_rr: bool = False) -> pd.DataFrame:
    rec = load_record(root, db, name, source, default_rhythm)
    ect = None
    if db in ATR_BEATS:
        ref = rec if source == "atr" else load_record(root, db, name, "atr", default_rhythm)
        ect = ref.ann_sample[np.isin(ref.ann_symbol, list(ECTOPIC_SYMBOLS))] / ref.fs
    return record_table(rec, rule, wcfg, ect, keep_rr=keep_rr)

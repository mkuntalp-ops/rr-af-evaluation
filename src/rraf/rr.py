"""RR series construction, ectopy rules and fixed-length windowing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import BEAT_SYMBOLS, NORMAL_SYMBOLS, Record, rhythm_at

ECTOPY_RULES = ("bridge", "exclude", "keep")


@dataclass(frozen=True)
class RRSeries:
    t_end: np.ndarray  # time of the beat that closes the interval, seconds
    rr: np.ndarray  # seconds
    rhythm: np.ndarray  # rhythm label at the closing beat


def build_rr(rec: Record, rule: str, rr_min: float = 0.25, rr_max: float = 2.5) -> RRSeries:
    """Build RR intervals.

    bridge  : drop every annotation that is not 'N', then difference the remaining beats. An
              interval that spans a removed beat is the sum of its two neighbours (thesis rule).
    exclude : keep an interval only if both of its beats are 'N' and adjacent in the beat list.
    keep    : difference all beats regardless of type.
    """
    if rule not in ECTOPY_RULES:
        raise ValueError(f"unknown ectopy rule {rule!r}")
    wanted = NORMAL_SYMBOLS if rule == "bridge" else BEAT_SYMBOLS
    sel = np.isin(rec.ann_symbol, list(wanted))
    s, sym = rec.ann_sample[sel], rec.ann_symbol[sel]
    rr = np.diff(s) / rec.fs
    end = s[1:]
    ok = (rr >= rr_min) & (rr <= rr_max)
    if rule == "exclude":
        normal = np.isin(sym, list(NORMAL_SYMBOLS))
        ok &= normal[1:] & normal[:-1]
    return RRSeries(end[ok] / rec.fs, rr[ok], rhythm_at(rec, end[ok]))


@dataclass(frozen=True)
class Windows:
    index: np.ndarray  # window number from record start
    start: np.ndarray  # first RR of each window in the series
    stop: np.ndarray
    af_fraction: np.ndarray


def window(series: RRSeries, length_s: float = 60.0, min_rr: int = 20,
           duration_s: float | None = None) -> Windows:
    """Non-overlapping windows on the record clock; an RR belongs to the window of its closing beat.

    The last window is dropped because the recording ends inside it. With LTAFDB .qrs beats this
    gives the window counts printed in the thesis (110,339 in total, 1,441 in record 39).
    When the signal duration is known (CinC 2017), every window that ends inside it is kept instead.
    """
    w = np.floor(series.t_end / length_s).astype(np.int64)
    index, start, count = np.unique(w, return_index=True, return_counts=True)
    stop = start + count
    cum_af = np.concatenate([[0], np.cumsum(series.rhythm == "AFIB")])
    complete = index < w[-1] if duration_s is None else (index + 1) * length_s <= duration_s + 1e-9
    keep = (count >= min_rr) & complete
    frac = (cum_af[stop] - cum_af[start]) / count
    return Windows(index[keep], start[keep], stop[keep], frac[keep])

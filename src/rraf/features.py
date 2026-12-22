"""The 16 HRV features of the thesis, computed on one window of RR intervals (seconds).

Choices the thesis slides do not specify are marked CHOICE.
"""

from __future__ import annotations

import numpy as np

TIME = ["mean_rr", "mean_hr", "sdnn", "rmssd", "pnn50"]
FREQUENCY = ["lf", "hf", "lf_hf"]
NONLINEAR = ["sd1", "sd2", "sd1_sd2", "sampen", "permen", "dfa_a1", "dfa_a2", "higuchi"]
FEATURE_SETS = {
    "time": TIME,
    "nonlinear": NONLINEAR,
    "time+nonlinear": TIME + NONLINEAR,
    "all": TIME + NONLINEAR + FREQUENCY,
}
ALL_FEATURES = TIME + FREQUENCY + NONLINEAR
# E12 sensitivity (Phase 3): DFA alpha2 is undefined in most windows and its missingness depends on class
SENSITIVITY_SETS = {"time+nonlinear-alpha2": [f for f in TIME + NONLINEAR if f != "dfa_a2"]}


def sample_entropy(x: np.ndarray, m: int = 2, r_sd: float = 0.2) -> float:
    """-ln(A/B), Chebyshev distance <= r, self-matches excluded. NaN if A or B is zero."""
    n = len(x)
    r = r_sd * np.std(x, ddof=1)
    if n <= m + 1 or not r > 0:
        return np.nan
    d = np.abs(x[:, None] - x[None, :]) <= r
    k = n - m  # the same n-m templates are used for both lengths
    close_m = np.ones((k, k), dtype=bool)
    for i in range(m):
        close_m &= d[i : i + k, i : i + k]
    close_m1 = close_m & d[m : m + k, m : m + k]
    b = close_m.sum() - k
    a = close_m1.sum() - k
    return float(-np.log(a / b)) if a > 0 and b > 0 else np.nan


def permutation_entropy(x: np.ndarray, m: int = 3) -> float:
    """Normalised to [0, 1]. CHOICE: ties are ranked in order of appearance."""
    n = len(x) - m + 1
    if n < 2:
        return np.nan
    order = np.argsort(np.lib.stride_tricks.sliding_window_view(x, m), axis=1, kind="stable")
    codes = order @ (m ** np.arange(m))
    p = np.unique(codes, return_counts=True)[1] / n
    return float(-(p * np.log(p)).sum() / np.log(np.prod(np.arange(1, m + 1)))) + 0.0


def dfa_alpha(x: np.ndarray, n_min: int, n_max: int, min_scales: int = 5) -> float:
    """DFA-1 exponent over integer box sizes n_min..n_max. NaN with fewer than min_scales sizes.

    Five sizes reproduce the 57.98% undefined alpha2 reported in the thesis.
    """
    if n_max - n_min + 1 < min_scales or len(x) < n_max:
        return np.nan
    y = np.cumsum(x - x.mean())
    sizes = np.arange(n_min, n_max + 1)
    f = np.empty(len(sizes))
    for i, n in enumerate(sizes):
        boxes = y[: len(y) // n * n].reshape(-1, n)
        t = np.arange(n) - (n - 1) / 2
        centred = boxes - boxes.mean(axis=1, keepdims=True)
        slope = centred @ t / (t @ t)
        f[i] = np.sqrt(np.mean((centred - slope[:, None] * t) ** 2))
    if not np.all(f > 0):
        return np.nan
    return float(np.polyfit(np.log(sizes), np.log(f), 1)[0])


def higuchi_fd(x: np.ndarray, k_max: int = 10) -> float:
    n = len(x)
    if n < k_max + 2:
        return np.nan
    ks = np.arange(1, k_max + 1)
    lengths = np.empty(k_max)
    for k in ks:
        per_start = []
        for m in range(k):
            steps = (n - 1 - m) // k
            path = np.abs(np.diff(x[m : m + steps * k + 1 : k])).sum()
            per_start.append(path * (n - 1) / (steps * k) / k)
        lengths[k - 1] = np.mean(per_start)
    if not np.all(lengths > 0):
        return np.nan
    return float(np.polyfit(np.log(1 / ks), np.log(lengths), 1)[0])


def spectral(t: np.ndarray, rr: np.ndarray, fs: float = 4.0) -> tuple[float, float, float]:
    """LF and HF power (s^2) from a 4 Hz resampled, Hann-windowed periodogram.

    CHOICE: linear interpolation; cubic splines overshoot across gaps.
    """
    grid = np.arange(t[0], t[-1], 1 / fs)
    if len(grid) < 16:
        return np.nan, np.nan, np.nan
    x = np.interp(grid, t, rr)
    w = np.hanning(len(x))
    psd = np.abs(np.fft.rfft((x - x.mean()) * w)) ** 2 / (fs * (w**2).sum())
    psd[1:] *= 2
    f = np.fft.rfftfreq(len(x), 1 / fs)
    df = f[1]
    lf = psd[(f >= 0.04) & (f < 0.15)].sum() * df
    hf = psd[(f >= 0.15) & (f < 0.40)].sum() * df
    return float(lf), float(hf), float(lf / hf) if hf > 0 else np.nan


def window_features(t_end: np.ndarray, rr: np.ndarray) -> dict[str, float]:
    diff = np.diff(rr)
    var_rr, var_d = np.var(rr, ddof=1), np.var(diff, ddof=1)
    sd1 = np.sqrt(var_d / 2)
    sd2 = np.sqrt(max(2 * var_rr - var_d / 2, 0.0))
    lf, hf, ratio = spectral(t_end, rr)
    return {
        "mean_rr": rr.mean(),
        "mean_hr": (60 / rr).mean(),
        "sdnn": np.sqrt(var_rr),
        "rmssd": np.sqrt(np.mean(diff**2)),
        "pnn50": 100 * np.mean(np.abs(diff) > 0.05),
        "lf": lf, "hf": hf, "lf_hf": ratio,
        "sd1": sd1, "sd2": sd2, "sd1_sd2": sd1 / sd2 if sd2 > 0 else np.nan,
        "sampen": sample_entropy(rr),
        "permen": permutation_entropy(rr),
        "dfa_a1": dfa_alpha(rr, 4, 16),
        "dfa_a2": dfa_alpha(rr, 16, len(rr) // 4),
        "higuchi": higuchi_fd(rr),
    }

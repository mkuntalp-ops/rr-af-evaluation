"""Checks for the fixes made after the external code audit of commit 30acd67 (CODE-01 to CODE-05)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit1_analyses import adjacent_pairs, gap_aware  # noqa: E402
from phase3_clinical import alarm_burden, calibration_fit  # noqa: E402
from phase3_stats import contrast  # noqa: E402

from rraf.features import window_features  # noqa: E402


def test_calibration_fit_is_nan_without_both_classes_or_with_separation():
    lp = np.linspace(-3, 3, 50)
    w = np.ones(50)
    assert np.isnan(calibration_fit(lp, np.zeros(50), w)).all()  # no AF in the draw
    assert np.isnan(calibration_fit(lp, np.ones(50), w)).all()
    sep = (lp > 0).astype(float)  # complete separation: the slope has no finite estimate
    assert np.isnan(calibration_fit(lp, sep, w)[1])
    rng = np.random.default_rng(1)
    y = (rng.random(50) < 1 / (1 + np.exp(-lp))).astype(float)
    assert np.isfinite(calibration_fit(lp, y, w)).all()


def test_alarm_burden_uses_subjects_with_non_af_time():
    # subject A: only AF windows (cannot raise a false alarm); B: no false alarm; C: one episode
    df = pd.DataFrame({"record": list("AABBCC"), "window": [0, 1, 0, 1, 0, 1], "y": [1, 1, 0, 0, 0, 0]})
    score = np.array([0.9, 0.9, 0.1, 0.1, 0.9, 0.1])
    names = np.array(list("ABC"))
    out = alarm_burden(df, score, 0.5, 60, pd.Series(list("ABC"), index=list("ABC")), np.ones((3, 3)), names)
    assert out["subjects"] == 3 and out["subjects_at_risk"] == 2 and out["subjects_with_episode"] == 1
    assert out["episodes_per_24h_subject_q1"] == np.quantile([0.0, 720.0], 0.25)  # 1 episode in 2 min -> 720 per 24 h


def test_contrast_drops_undefined_draws():
    # one AF subject among many: some draws contain no AF and give no AUC
    rng = np.random.default_rng(0)
    n = 30
    df = pd.DataFrame({"record": np.repeat([f"r{i}" for i in range(n)], 4), "y": 0})
    df.loc[df.record == "r0", "y"] = 1
    df["m|a|0"], df["m|b|0"] = rng.random(len(df)), rng.random(len(df))
    r = contrast(df, "m|a", "m|b", "x", {"bootstrap": {"n": 200, "seed": 0}}, 0.005)
    assert 0 < r["valid_draws"] < 200
    assert 0 <= r["p_two_sided"] <= 1 and np.isfinite(r["lo95"])


def test_gap_aware_features_skip_pairs_across_a_gap():
    # beats at 0, 1, 2, [excluded interval 2 -> 2.4], 2.4, 3.4, 4.4 ... two runs with no shared beat
    t_end = np.array([1.0, 2.0, 3.4, 4.4, 5.4])
    rr = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    assert adjacent_pairs(t_end, rr, 1e-6).tolist() == [True, False, True, True]
    rr2 = np.array([0.8, 0.9, 1.4, 1.5, 1.6])
    t2 = np.array([0.8, 1.7, 3.5, 5.0, 6.6])  # gap between 1.7 and 3.5 - 1.4 = 2.1
    g = gap_aware(t2, rr2, 1e-6)
    d = np.array([0.1, 0.1, 0.1])  # adjacent differences only; 0.5 across the gap is skipped
    assert g["n_gaps"] == 1 and np.isclose(g["rmssd"], np.sqrt(np.mean(d**2)))
    assert g["pnn50"] == 100 * np.mean(d > 0.05)
    # without gaps the gap-aware values equal the published features
    t3 = np.cumsum(rr2)
    g3, f3 = gap_aware(t3, rr2, 1e-6), window_features(t3, rr2)
    for k in ("rmssd", "pnn50", "sd1", "sd2", "sd1_sd2"):
        assert np.isclose(g3[k], f3[k])

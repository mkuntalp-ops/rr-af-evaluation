import numpy as np
import pytest
from sklearn import metrics as skm

from rraf import features as F
from rraf.io import Record
from rraf.metrics import ClusterAUC, cluster_weights, summary, threshold_metrics
from rraf.rr import build_rr, window


def make_record(times, symbols, rhythm=((0.0, "N"),), fs=100.0):
    return Record("toy", "1", fs, "atr", np.round(np.array(times) * fs).astype(int),
                  np.array(list(symbols)), np.array([int(t * fs) for t, _ in rhythm]),
                  np.array([r for _, r in rhythm]))


# --- RR construction -------------------------------------------------------------------------

def test_ectopy_rules_on_premature_beat():
    rec = make_record([0, 1, 2, 2.6, 4, 5], "NNNVNN")
    assert build_rr(rec, "keep").rr.tolist() == pytest.approx([1, 1, 0.6, 1.4, 1])
    assert build_rr(rec, "exclude").rr.tolist() == pytest.approx([1, 1, 1])
    assert build_rr(rec, "bridge").rr.tolist() == pytest.approx([1, 1, 2, 1])  # spans the V beat


def test_artifact_marks_are_never_beats():
    rec = make_record([0, 1, 1.4, 2, 3], "NN|NN")
    for rule in ("keep", "exclude", "bridge"):
        assert build_rr(rec, rule).rr.tolist() == pytest.approx([1, 1, 1])


def test_windows_do_not_overlap_and_label_by_majority():
    t = np.arange(0, 200, 1.0)
    rec = make_record(t, "N" * 200, rhythm=((0, "N"), (75, "AFIB")))
    s = build_rr(rec, "keep")
    w = window(s)
    assert w.index.tolist() == [0, 1, 2]  # the fourth window is incomplete
    assert (w.start[1:] >= w.stop[:-1]).all()
    assert w.af_fraction.tolist() == pytest.approx([0, 45 / 60, 1])


# --- features --------------------------------------------------------------------------------

def test_sample_entropy_matches_direct_count():
    x = np.random.default_rng(0).normal(1, 0.1, 60)
    r, n, m = 0.2 * x.std(ddof=1), len(x), 2
    a = b = 0
    for i in range(n - m):
        for j in range(i + 1, n - m):
            if np.max(np.abs(x[i:i + m] - x[j:j + m])) <= r:
                b += 1
                a += abs(x[i + m] - x[j + m]) <= r
    assert F.sample_entropy(x) == pytest.approx(-np.log(a / b))


def test_permutation_entropy_limits():
    assert F.permutation_entropy(np.arange(50.0)) == 0
    assert F.permutation_entropy(np.random.default_rng(0).normal(size=20000)) == pytest.approx(1, abs=1e-3)


def test_dfa_white_noise_and_random_walk():
    e = np.random.default_rng(0).normal(size=20000)
    assert F.dfa_alpha(e, 16, 200) == pytest.approx(0.5, abs=0.05)
    assert F.dfa_alpha(np.cumsum(e), 16, 200) == pytest.approx(1.5, abs=0.05)
    assert np.isnan(F.dfa_alpha(e[:60], 16, 15))


def test_higuchi_line_and_noise():
    assert F.higuchi_fd(np.arange(1000.0)) == pytest.approx(1, abs=1e-6)
    assert F.higuchi_fd(np.random.default_rng(0).normal(size=20000)) == pytest.approx(2, abs=0.02)


def test_spectral_peak_lands_in_hf():
    t = np.arange(0, 60, 0.8)
    lf, hf, _ = F.spectral(t, 0.8 + 0.05 * np.sin(2 * np.pi * 0.25 * t))
    assert hf > 20 * lf
    gain = np.sinc(0.25 * 0.8) ** 2  # amplitude response of linear interpolation at 0.25 Hz
    assert hf == pytest.approx(0.05**2 / 2 * gain**2, rel=0.02)


def test_poincare_identity_and_all_features_present():
    rr = np.random.default_rng(1).normal(0.8, 0.1, 75)
    f = F.window_features(np.cumsum(rr), rr)
    assert set(f) == set(F.ALL_FEATURES) and len(f) == 16
    assert f["sd1"] ** 2 + f["sd2"] ** 2 == pytest.approx(2 * f["sdnn"] ** 2)


# --- metrics ---------------------------------------------------------------------------------

def test_threshold_metrics_by_hand():
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    p = [1, 1, 1, 0, 1, 1, 0, 0, 0, 0]
    m = threshold_metrics(y, p)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (3, 2, 4, 1)
    assert m["sensitivity"] == 0.75 and m["specificity"] == pytest.approx(4 / 6)
    assert m["ppv"] == 0.6 and m["npv"] == 0.8
    assert m["macro_f1"] == pytest.approx((6 / 9 + 8 / 11) / 2)


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 3000)
    s = np.round(np.clip(0.3 * y + rng.uniform(0, 0.7, 3000), 0, 1), 2)  # many ties
    m, p = summary(y, s), s >= 0.5
    assert m["roc_auc"] == pytest.approx(skm.roc_auc_score(y, s))
    assert m["mcc"] == pytest.approx(skm.matthews_corrcoef(y, p))
    assert m["macro_f1"] == pytest.approx(skm.f1_score(y, p, average="macro"))
    assert m["sensitivity"] == pytest.approx(skm.recall_score(y, p))
    assert m["specificity"] == pytest.approx(skm.recall_score(y, p, pos_label=0))


def test_single_class_and_never_predicted():
    m = threshold_metrics(np.ones(5), np.zeros(5))
    assert m["sensitivity"] == 0 and np.isnan(m["specificity"]) and np.isnan(m["ppv"])
    assert np.isnan(ClusterAUC(np.ones(5), np.arange(5), np.arange(5))())


def test_cluster_bootstrap_auc_equals_resampled_auc():
    rng = np.random.default_rng(0)
    c = np.repeat(np.arange(10), 50)
    y = rng.integers(0, 2, 500)
    s = np.round(y * 0.5 + rng.normal(size=500), 1)
    auc = ClusterAUC(y, s, c)
    draws = cluster_weights(10, 5, 0)
    assert auc(draws) == pytest.approx([auc(w) for w in draws])
    for w in draws:
        idx = np.concatenate([np.tile(np.flatnonzero(c == k), n) for k, n in enumerate(w)])
        assert auc(w) == pytest.approx(skm.roc_auc_score(y[idx], s[idx]))

"""Checks for the review round 5 analyses (paired common-window comparison, fold reconstruction)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review5_analyses import fold_map, paired  # noqa: E402

BOOT = {"n": 200, "seed": 0}


def test_paired_differences_by_hand():
    cluster = np.repeat(["a", "b", "c", "d"], 5)
    y = np.tile([1, 0, 0, 0, 0], 4)
    s_a = np.tile([0.9, 0.1, 0.1, 0.1, 0.1], 4)
    s_b = np.tile([0.9, 0.8, 0.1, 0.1, 0.1], 4)  # one extra false positive in every subject
    t = paired(y, s_a, s_b, cluster, 0.5, BOOT).set_index("metric")
    assert np.isclose(t.loc["specificity", "delta"], -0.25) and np.isclose(t.loc["ppv", "delta"], -0.5)
    assert t.loc["sensitivity", "delta"] == 0
    # every subject is identical, so a paired cluster bootstrap has no spread
    assert np.isclose(t.loc["specificity", "delta_lo"], -0.25) and np.isclose(t.loc["specificity", "delta_hi"], -0.25)


def test_paired_drops_draws_without_af():
    cluster = np.repeat([f"r{i}" for i in range(6)], 3)
    y = (cluster == "r0").astype(int)
    s = np.random.default_rng(0).random(len(y))
    t = paired(y, s, s, cluster, 0.5, BOOT).set_index("metric")
    assert 0 < t.loc["sensitivity", "valid_draws"] < 200 and t.loc["specificity", "valid_draws"] == 200
    assert (t.delta == 0).all()


def test_fold_map_keeps_records_together():
    df = pd.DataFrame({"record": np.repeat([f"r{i}" for i in range(10)], 4), "y": np.tile([0, 1], 20)})
    f = fold_map(df, {"cv": {"n_splits": 5, "repeats": 2, "seeds": [0, 1]}})
    assert f.shape == (40, 2) and (pd.DataFrame(f).groupby(df.record).nunique() == 1).all().all()
    assert set(f[:, 0]) == set(range(5))

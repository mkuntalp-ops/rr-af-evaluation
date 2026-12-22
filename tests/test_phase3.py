"""Phase 3 helpers checked against hand calculations and known parameters."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from phase3_clinical import episodes, logistic  # noqa: E402
from phase3_stats import holm  # noqa: E402


def test_holm_by_hand():
    # p sorted 0.01, 0.02, 0.04 -> 3*0.01=0.03, 2*0.02=0.04, 1*0.04=0.04 (monotone)
    assert np.allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])
    assert np.allclose(holm([0.5, 0.6]), [1.0, 1.0])


def test_logistic_recovers_known_calibration():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 2, 200_000)
    y = rng.random(len(x)) < 1 / (1 + np.exp(-(0.3 + 0.7 * x)))
    a, b = logistic(x, y.astype(float), np.ones(len(x)))
    assert abs(a - 0.3) < 0.03 and abs(b - 0.7) < 0.02
    # perfectly calibrated scores: intercept with slope fixed at 1 is ~0
    y2 = rng.random(len(x)) < 1 / (1 + np.exp(-x))
    assert abs(logistic(x, y2.astype(float), np.ones(len(x)), offset_only=True)[0]) < 0.02


def test_alarm_episodes_split_on_gaps_records_and_af():
    df = pd.DataFrame({"record": ["a"] * 7 + ["b"] * 2, "window": [0, 1, 2, 4, 5, 6, 7, 0, 1],
                       "y": [0, 0, 0, 0, 1, 0, 0, 0, 0]})
    flag = pd.Series([1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=bool)
    # a: run {0,1}; window 4 alone (gap after 2); 5 is AF so not a false alarm; {6,7} -> 3 episodes. b: {0,1} -> 1
    assert episodes(df, flag).to_dict() == {"a": 3, "b": 1}


def test_portable_model_imputes_and_validates():
    import json

    import pytest

    from rraf.predict import PortableModel

    d = Path(__file__).resolve().parents[1] / "models/xgb_time_nonlinear_w60"
    if not (d / "booster.json").exists():
        pytest.skip("final model not saved")
    m = PortableModel(d)
    med = json.loads((d / "imputer.json").read_text())["medians"]
    filled = pd.DataFrame([med], columns=m.features)
    empty = pd.DataFrame([[np.nan] * len(m.features)], columns=m.features)
    assert m.predict_proba(empty)[0] == m.predict_proba(filled)[0]  # NaN -> training median
    with pytest.raises(ValueError):
        m.predict_proba(filled.drop(columns="rmssd"))

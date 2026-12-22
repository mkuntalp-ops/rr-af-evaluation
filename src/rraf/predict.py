"""Apply the saved final model without pickles: imputation medians (JSON) + XGBoost booster (JSON).

Input: one row per RR window, columns named as in `features` of imputer.json, computed with
rraf.features.window_features on the window definition in the model card. Output: P(AF window).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


class PortableModel:
    def __init__(self, model_dir: str | Path):
        d = Path(model_dir)
        spec = json.loads((d / "imputer.json").read_text())
        self.features = spec["features"]
        self.medians = np.asarray(spec["medians"], float)
        self.threshold = spec["threshold"]
        self.booster = xgb.Booster()
        self.booster.load_model(d / "booster.json")

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.features if f not in X]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        v = X[self.features].to_numpy(float)
        if np.isinf(v).any():
            raise ValueError("infinite feature values")
        v = np.where(np.isnan(v), self.medians, v)
        return self.booster.predict(xgb.DMatrix(v, feature_names=self.features))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X) >= self.threshold).astype(int)

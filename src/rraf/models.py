"""Fixed-setting classifiers. Every learned preprocessing step sits inside the pipeline."""

from __future__ import annotations

import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# The thesis used liblinear; keep it and silence only this notice.
warnings.filterwarnings("ignore", message="The solver 'liblinear' was deprecated", category=FutureWarning)


def make_model(name: str, params: dict, seed: int, n_jobs: int) -> Pipeline:
    impute = SimpleImputer(strategy="median")
    if name == "lr":
        return make_pipeline(impute, StandardScaler(), LogisticRegression(random_state=seed, **params))
    if name == "rf":
        return make_pipeline(impute, RandomForestClassifier(random_state=seed, n_jobs=n_jobs, **params))
    if name == "xgb":
        return make_pipeline(impute, XGBClassifier(random_state=seed, n_jobs=n_jobs, **params))
    raise ValueError(f"unknown model {name!r}")

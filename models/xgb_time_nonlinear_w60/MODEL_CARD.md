# Model card: RR-interval AF window classifier (XGBoost, time + nonlinear HRV)

**Purpose.** Research model. It estimates whether a 60 s window of ECG-derived RR intervals is
mostly atrial fibrillation. It is not a medical device and has not been evaluated prospectively.

## Input
- One row per non-overlapping 60 s window, aligned to the recording clock.
- RR intervals in seconds, between 0.25 and 2.5 s. Only intervals between two normal beats (N, L, R, B)
  are kept; intervals next to an ectopic beat are dropped. At least 20 RR intervals per window.
- 13 features, computed with `rraf.features.window_features`. Order and names are in `imputer.json`:
  mean_rr (s), mean_hr (bpm), sdnn (s), rmssd (s), pnn50 (%), sd1, sd2 (s), sd1_sd2, sampen
  (m=2, r=0.2·SD), permen (order 3), dfa_a1 (scales 4–16), dfa_a2 (16 to N/4, at least 5 scales),
  higuchi (kmax 10).
- Missing values (NaN) are replaced by the training medians in `imputer.json`. DFA α2 is missing in
  about 62% of training windows; removing it did not change the ROC-AUC (`results/phase3/e11_e12_contrasts.csv`).

## Output
P(AF window). The operating threshold is 0.5. It was fixed in advance and never tuned.

## Training
- Data: AFDB and LTAFDB (PhysioNet 1.0.0), 126,614 windows, 66,357 of them AF, 109 subjects.
- Beat annotations: AFDB `.qrsc` where available, otherwise `.qrs`; LTAFDB reference `.atr`.
- Excluded: windows before the first rhythm label.
- Label: a window is AF if at least 50% of its RR intervals fall in reference `(AFIB` episodes.
  Atrial flutter and junctional rhythm count as non-AF.
- Model: XGBoost with 300 trees, depth 5, learning rate 0.05, subsample 0.8, seed 42, inside a
  pipeline with median imputation. No hyperparameter search.

## Expected performance (`results/e3_e4_metrics.csv`, `results/phase2/`, `results/phase3/`)
- Subject-grouped CV: ROC-AUC 0.997, sensitivity 98.3%, specificity 98.4%.
- External databases, without retraining: ROC-AUC 0.959–0.996. Specificity and PPV drop; for
  example, PPV was 49.9% on CinC 2017 (30 s, single lead).
- Calibration does not transfer: calibration intercepts ranged from −3.7 to +2.1 across databases.
  Recalibrate before reading the output as a probability.
- Known failure modes: atrial flutter (61% flagged in cross-validation, 16 of 16 windows on MITDB), RR series from
  unaudited QRS detectors, low AF prevalence, and poor signal quality (detector disagreement).

## Use
```python
from rraf.predict import PortableModel
m = PortableModel("models/xgb_time_nonlinear_w60")
p = m.predict_proba(features_df)  # features_df: columns as in imputer.json
```
- `pipeline.joblib` needs the package versions listed in `manifest.json`.
- `booster.json` and `imputer.json` need only xgboost. Both reproduce the same scores
  (checks in `manifest.json`).
- Training-data licences follow PhysioNet's terms for each database.
- The CinC 2017 results come from a separate 30 s model: `models/xgb_time_nonlinear_w30/MODEL_CARD.md`.

# Model card: RR-interval AF window classifier, 30 s windows (XGBoost, time + nonlinear HRV)

**Purpose.** Research model. It is the model behind the CinC 2017 external test of the manuscript
("AFDB+LTAFDB → CinC 2017 (30 s)"). It was saved after the external code audit (CODE-09); it was
refitted with the same data, settings and seed and reproduces the saved CinC 2017 predictions exactly
(`checks` in `manifest.json`). It is not a medical device.

## Differences from the 60 s model (`../xgb_time_nonlinear_w60/MODEL_CARD.md`)
- Non-overlapping 30 s windows; at least 20 valid RR intervals per window.
- Training data: AFDB and LTAFDB, 244,423 windows, 132,252 of them AF, 109 subjects.
- DFA α2 needs at least 80 RR intervals, so it is undefined in 99.8% of 30 s training windows (defined
  in 443, all AF) and in 99.6% of the analysed CinC 2017 windows (`results/audit1/dfa_a2_missing_w30.csv`).
  It is imputed with the training median, so the model in effect uses twelve features. No ablation
  without α2 was run at 30 s.

Everything else (beat rule, labels, features, settings, threshold 0.5, use of `PortableModel`) is as in
the 60 s model card. On CinC 2017 the beats were detected with XQRS; see the manuscript for results.

```python
from rraf.predict import PortableModel
m = PortableModel("models/xgb_time_nonlinear_w30")
```

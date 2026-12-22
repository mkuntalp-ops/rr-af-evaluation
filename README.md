# Cross-database evaluation of an RR-interval atrial fibrillation detector

Code, configurations, saved models and result files for a study of how the discrimination, operating
point, calibration and false-alarm burden of an RR-interval atrial fibrillation (AF) detector carry over
from two development databases (AFDB, LTAFDB) to others (MITDB, NSRDB, CinC 2017).

A manuscript describing the study is being prepared for submission. This is research code: it is not a medical device and has not been
evaluated prospectively.

## Contents

| Path | What it holds |
|---|---|
| `src/rraf/` | Reading annotations, RR rules, windows, features, models, metrics, prediction |
| `scripts/` | One script per step (order below) |
| `configs/` | Fixed settings and analysis plans, with the date and status (post hoc or not) of each |
| `results/` | Result tables (CSV) and run records (JSON: settings, package versions, SHA-256 of code and inputs) |
| `models/` | Final 60 s model and the 30 s model used for CinC 2017, each with a model card |
| `figures/` | Figures 1–4 and S1–S4 of the manuscript |
| `tests/` | Unit tests; they need no data |

## Set-up

Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
```

## Data

No ECG data are included. Download the annotation files of the four Holter databases (checksums are verified):

```bash
for db in afdb ltafdb mitdb nsrdb; do scripts/download_annotations.sh $db data/raw; done
```

Download the CinC 2017 training set and the version 3 labels from
[PhysioNet](https://doi.org/10.13026/d3hm-sf11), then set the two paths under `cinc2017:` in
`configs/phase2.yaml` (they point to a local disk). `results/audit1/cinc2017_SHA256SUMS.txt` lists the
checksums of the files we used.

## Reproducing the analyses

Run in this order; new files replace those in `results/` and `figures/`.

```bash
mkdir -p docs   # some scripts also write working tables here, in Turkish
# development data and data-definition arms
uv run python scripts/build_features.py
uv run python scripts/annotation_audit.py
uv run python scripts/run_models.py thesis --rf --holdout          # "thesis" = the original protocol
uv run python scripts/run_models.py thesis --drop-unlabelled --holdout
for a in ref_bridge ref_exclude ref_keep; do uv run python scripts/run_models.py $a; done
uv run python scripts/run_models.py ref_exclude --drop-afl-j
uv run python scripts/run_models.py ref_exclude --drop-unlabelled  # primary analysis
uv run python scripts/evaluate.py
uv run python scripts/make_figures.py && uv run python scripts/error_analysis.py
# external tests, window lengths, deep-learning reference
uv run python scripts/build_phase2.py
uv run python scripts/run_external.py
for L in 30 60 120; do uv run python scripts/run_models.py dev_w$L --config configs/phase2.yaml --drop-unlabelled; done
uv run python scripts/run_dl.py
uv run python scripts/evaluate.py --config configs/phase2.yaml && uv run python scripts/make_phase2_report.py
# contrasts, calibration, alarm burden, final models
uv run python scripts/run_models.py ref_exclude --drop-unlabelled --alpha2-sensitivity
uv run python scripts/phase3_stats.py && uv run python scripts/phase3_clinical.py
uv run python scripts/save_final_model.py && uv run python scripts/save_final_model.py --window 30
uv run python scripts/compare_distributions.py
uv run python scripts/make_flow_diagram.py
# post hoc analyses (plans in the configuration files of the same name)
uv run python scripts/review1_analyses.py
uv run python scripts/audit1_analyses.py
uv run python scripts/review5_analyses.py
uv run python scripts/review6_analyses.py
uv run python scripts/make_manuscript_figures.py
```

The deep-learning reference depends on the hardware and may differ slightly.

## Notes on provenance

- The files were copied unchanged from a private development repository (commit in `SOURCE_COMMIT`).
  Commit identifiers and some paths in run records and comments (for example `docs/reviews/`) refer to it.
- Not included: the original study's code and the files that compare it with this reimplementation, the
  manuscript files with the scripts and tests that depend on them. The window-level predictions are not in
  the repository but are attached to the release
  [v1.0.0](https://github.com/mkuntalp-ops/rr-af-evaluation/releases/tag/v1.0.0).
- An AI assistant (Claude, Anthropic) wrote most of the code under the authors' direction. "Review" and
  "audit" in file names refer to checks by AI models, not to independent human review.

## Licences and sources

The code and the saved models are released under the MIT licence (see `LICENSE`).

The result files contain information from the following databases, which PhysioNet makes available under the
[Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/); please cite them
when you use the results:

- MIT-BIH Atrial Fibrillation Database, https://doi.org/10.13026/C2MW2D
- Long Term AF Database, https://doi.org/10.13026/C2QG6Q
- MIT-BIH Arrhythmia Database, https://doi.org/10.13026/C2F305
- MIT-BIH Normal Sinus Rhythm Database, https://doi.org/10.13026/C2NK5R
- PhysioNet/Computing in Cardiology Challenge 2017, https://doi.org/10.13026/d3hm-sf11

The databases and their creators do not endorse this work.

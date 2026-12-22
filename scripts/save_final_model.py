"""TRIPOD+AI item 22: fit the final model once on all primary development data and save it.

Specification fixed before Phase 3 (not chosen from results): XGBoost, time+nonlinear features,
thesis hyperparameters except colsample_bytree 1.0 (K7), seed 42, median imputation; AFDB + LTAFDB 60 s windows, reference beats,
RR next to ectopy excluded, unlabelled windows excluded (K1). This is the model behind the
"AFDB+LTAFDB -> X" external tests, so its scores must reproduce those saved predictions.

Writes models/xgb_time_nonlinear_w<L>/: pipeline.joblib (sklearn pipeline, version-bound),
booster.json + imputer.json (portable, see rraf.predict), manifest.json.

--window 30 saves the 30 s model behind the CinC 2017 test the same way (audit CODE-09); in 30 s
windows DFA alpha2 is almost always undefined (results/audit1/dfa_a2_missing_w30.csv).
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from rraf.features import FEATURE_SETS
from rraf.models import make_model
from rraf.predict import PortableModel
from rraf.runinfo import run_info, sha256

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_external import load  # noqa: E402  same row selection as the external tests

FS = "time+nonlinear"
TESTS = {60: ("mitdb", "nsrdb"), 30: ("cinc2017",)}  # external tests whose saved predictions must be reproduced


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=60, choices=sorted(TESTS))
    L = ap.parse_args().window
    OUT = ROOT / f"models/xgb_time_nonlinear_w{L}"
    cfg = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
    inputs = [ROOT / cfg["interim_dir"] / f"{d}_w{L}.parquet" for d in ("afdb", "ltafdb")]
    info = run_info(ROOT, inputs)
    train = pd.concat([load(cfg, d, L) for d in ("afdb", "ltafdb")], ignore_index=True)
    feats = FEATURE_SETS[FS]
    model = make_model("xgb", cfg["models"]["xgb"], cfg["model_seed"], n_jobs=2)  # n_jobs as in run_external
    model.fit(train[feats], train.y)
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT / "pipeline.joblib")
    imputer, clf = model[0], model[-1]
    clf.get_booster().save_model(OUT / "booster.json")
    (OUT / "imputer.json").write_text(json.dumps(
        {"features": feats, "medians": imputer.statistics_.tolist(), "threshold": cfg["threshold"]}, indent=1))

    # checks: (1) portable model == pipeline; (2) pipeline == saved external-test predictions
    checks = {}
    port = PortableModel(OUT)
    for db in TESTS[L]:
        test = load(cfg, db, L)
        p_pipe = model.predict_proba(test[feats])[:, 1]
        saved = pd.read_parquet(ROOT / cfg["predictions_dir"] / f"ext__afdb+ltafdb__{db}__w{L}.parquet")
        assert (saved.record.values == test.record.values).all() and (saved.window.values == test.window.values).all()
        checks[db] = {"windows": len(test),
                      "max_abs_diff_portable_vs_pipeline": float(np.abs(port.predict_proba(test) - p_pipe).max()),
                      "max_abs_diff_vs_saved_external_predictions": float(np.abs(saved[f"xgb|{FS}|0"].to_numpy() - p_pipe).max())}
    p_train = model.predict_proba(train[feats])[:, 1]
    checks["train"] = {"max_abs_diff_portable_vs_pipeline": float(np.abs(port.predict_proba(train) - p_train).max())}
    manifest = {"model": "xgb", "features": FS, "feature_order": feats, "params": cfg["models"]["xgb"],
                "seed": cfg["model_seed"], "threshold": cfg["threshold"],
                "training_data": {"databases": ["afdb", "ltafdb"], "window_s": L, "windows": len(train),
                                  "af_windows": int(train.y.sum()), "subjects": int(train.subject.nunique()),
                                  "beat_sources": cfg["sources"], "ectopy": cfg["ectopy"], "unlabelled_windows": "excluded"},
                "files_sha256": {p.name: sha256(p) for p in sorted(OUT.glob("*")) if p.name != "manifest.json"},
                "checks": checks, **info}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(checks, indent=1))


if __name__ == "__main__":
    main()

"""E6-E8: train on whole development databases, predict a database never used for training.

Output: data/predictions/phase2/ext__<train>__<test>__w<seconds>.parquet
"""

import json
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed

from rraf.features import FEATURE_SETS
from rraf.models import make_model
from rraf.runinfo import run_info

ROOT = Path(__file__).resolve().parents[1]
META = ["record", "subject", "db", "window", "y", "length_s", "main_rhythm", "n_ectopic_ref", "afl_fraction",
        "qrs_agreement"]


def load(cfg, db, length):
    df = pd.read_parquet(ROOT / cfg["interim_dir"] / f"{db}_w{length}.parquet")
    if cfg["drop_unlabelled"]:
        df = df[df.main_rhythm != ""]
    if db == "cinc2017":
        df = df[df.main_rhythm != "NOISY"].assign(subject=lambda d: d.record)
    return df.reset_index(drop=True)


def fit_predict(cfg, train, test, model, fs):
    m = make_model(model, cfg["models"][model], cfg["model_seed"], n_jobs=2)
    m.fit(train[FEATURE_SETS[fs]], train.y)
    return f"{model}|{fs}|0", m.predict_proba(test[FEATURE_SETS[fs]])[:, 1].astype("f4")


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
    pred, res = ROOT / cfg["predictions_dir"], ROOT / cfg["results_dir"]
    pred.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    inputs = sorted((ROOT / cfg["interim_dir"]).glob("*.parquet"))
    info = run_info(ROOT, inputs)
    for train_dbs, test_db, length in cfg["external"]:
        train = pd.concat([load(cfg, d, length) for d in train_dbs], ignore_index=True)
        test = load(cfg, test_db, length)
        assert not set(train.subject) & set(test.subject)
        jobs = [(m, fs) for m in cfg["models"] for fs in FEATURE_SETS]
        cols = dict(Parallel(n_jobs=4)(delayed(fit_predict)(cfg, train, test, m, fs) for m, fs in jobs))
        out = pd.concat([test[[c for c in META if c in test]], pd.DataFrame(cols)], axis=1)
        tag = f"ext__{'+'.join(train_dbs)}__{test_db}__w{length}"
        out.to_parquet(pred / f"{tag}.parquet")
        (res / f"run_{tag}.json").write_text(json.dumps(
            {"tag": tag, "train": train_dbs, "test": test_db, "length_s": length, "n_train": len(train),
             "n_test": len(test), "af_train": float(train.y.mean()), "af_test": float(test.y.mean()), **info}, indent=1))
        print(f"{tag}: train {len(train)} ({train.y.mean():.3f} AF) -> test {len(test)} ({test.y.mean():.3f} AF)")


if __name__ == "__main__":
    main()

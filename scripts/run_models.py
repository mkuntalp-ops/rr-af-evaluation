"""E3: record-disjoint predictions of one arm -> data/predictions/<tag>.parquet

Usage: run_models.py <arm> [--drop-afl-j] [--drop-unlabelled] [--rf] [--holdout]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from rraf.features import FEATURE_SETS, SENSITIVITY_SETS
from rraf.models import make_model
from rraf.runinfo import run_info

ROOT = Path(__file__).resolve().parents[1]


def fit_predict(df, train, test, model, feats, cfg):
    assert not set(df.record.iloc[train]) & set(df.record.iloc[test]), "record in both sets"
    m = make_model(model, cfg["models"][model], cfg["model_seed"], n_jobs=4)
    m.fit(df[feats].iloc[train], df.y.iloc[train])
    return m.predict_proba(df[feats].iloc[test])[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--drop-afl-j", action="store_true")
    ap.add_argument("--drop-unlabelled", action="store_true",
                    help="drop windows whose majority of intervals precede the first rhythm label")
    ap.add_argument("--rf", action="store_true", help="also run RF (first repeat only)")
    ap.add_argument("--holdout", action="store_true", help="also run the thesis 80/20 holdout")
    ap.add_argument("--alpha2-sensitivity", action="store_true",
                    help="only the E12 sensitivity feature sets, same folds; writes <tag>_alpha2")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text())
    src = ROOT / cfg.get("interim_dir", "data/interim") / f"{a.arm}.parquet"
    info = run_info(ROOT, [src])  # taken before the run, so it describes the code that ran
    df = pd.read_parquet(src)
    tag = a.arm
    if a.drop_afl_j:
        df = df[(df.afl_fraction == 0) & (df.j_fraction == 0)].reset_index(drop=True)
        tag += "_no_afl_j"
    if a.drop_unlabelled:
        df = df[df.main_rhythm != ""].reset_index(drop=True)
        tag += "_labelled"
    sets = SENSITIVITY_SETS if a.alpha2_sensitivity else FEATURE_SETS
    keep = ["record", "db", "window", "y"] + [c for c in ("subject", "length_s") if c in df]
    out, folds = df[keep].copy(), []
    models = ["lr", "xgb"] + (["rf"] if a.rf else [])
    for rep, seed in enumerate(cfg["cv"]["seeds"][: cfg["cv"]["repeats"]]):
        cv = GroupKFold(cfg["cv"]["n_splits"], shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(df, df.y, df.record)):
            folds.append({"repeat": rep, "fold": k, "test_records": sorted(set(df.record.iloc[te])),
                          "n_train": len(tr), "n_test": len(te),
                          "af_train": float(df.y.iloc[tr].mean()), "af_test": float(df.y.iloc[te].mean())})
            for m in models if rep == 0 else ["lr", "xgb"]:
                for fs, feats in sets.items():
                    if m == "rf" and fs not in ("time", "time+nonlinear"):
                        continue
                    col = f"{m}|{fs}|{rep}"
                    if col not in out:
                        out[col] = np.float32(np.nan)
                    out.iloc[te, out.columns.get_loc(col)] = fit_predict(df, tr, te, m, feats, cfg).astype("f4")
    assert out.filter(like="|").notna().all().all()
    if a.alpha2_sensitivity:
        assert not (a.rf or a.holdout)
        tag += "_alpha2"
    pred = ROOT / cfg.get("predictions_dir", "data/predictions")
    pred.mkdir(parents=True, exist_ok=True)
    out.to_parquet(pred / f"{tag}.parquet")
    if a.holdout:
        h = cfg["holdout"]
        tr, te = next(GroupShuffleSplit(1, test_size=h["test_size"], random_state=h["seed"]).split(df, df.y, df.record))
        ho = df.iloc[te][keep].copy()
        for m in ("lr", "rf", "xgb"):
            for fs, feats in FEATURE_SETS.items():
                ho[f"{m}|{fs}|0"] = fit_predict(df, tr, te, m, feats, cfg)
        ho.to_parquet(pred / f"{tag}_holdout.parquet")
    meta = {"arm": a.arm, "tag": tag, "config": cfg, "folds": folds, **info}
    res = ROOT / cfg.get("results_dir", "results")
    res.mkdir(parents=True, exist_ok=True)
    (res / f"run_{tag}.json").write_text(json.dumps(meta, indent=1))
    print(tag, "done", len(df), "windows", df.record.nunique(), "records")


if __name__ == "__main__":
    main()

"""Verification requested in the second pass of the GPT-6.2 Sol review. Plan: configs/review6.yaml (post hoc).

Outputs (results/review6/):
  mitdb_counts.csv    TP/FP/TN/FN on MITDB with all beats kept, by window group and label definition (PAPER-11)
  fold_manifest.csv   test fold of every development record in every repeat (PAPER-04)
  refit_folds.csv     every fold refitted: imputation values and scores against the saved ones (PAPER-04)
Run: uv run python scripts/review6_analyses.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from review5_analyses import CFG as C5  # noqa: E402
from review5_analyses import SCORE, fold_map  # noqa: E402

from rraf.features import FEATURE_SETS  # noqa: E402
from rraf.models import make_model  # noqa: E402
from rraf.runinfo import run_info  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/review6.yaml").read_text())
RES = ROOT / CFG["results_dir"]


def outcome(y, score, thr):
    y, p = np.asarray(y, bool), np.asarray(score, float) >= thr
    return {"windows": len(y), "tp": int((y & p).sum()), "fp": int((~y & p).sum()), "tn": int((~y & ~p).sum()), "fn": int((y & ~p).sum())}


def mitdb_counts():
    a, b = (pd.read_parquet(ROOT / C5["mitdb_common"][k]) for k in ("primary", "all_beats"))
    s = f"{SCORE}|0"
    m = b[["record", "window", "y", s]].merge(a[["record", "window", "y"]], on=["record", "window"], how="left", suffixes=("_all", "_primary"))
    both = m.y_primary.notna()
    rows = [("common, primary labels", both, "y_primary"), ("common, all-beats labels", both, "y_all"),
            ("only with all beats kept", ~both, "y_all"), ("all windows, all-beats labels", both | ~both, "y_all")]
    t = pd.DataFrame([{"group": g} | outcome(m.loc[k, y], m.loc[k, s], CFG["threshold"]) for g, k, y in rows]).set_index("group")
    assert (t.iloc[1] + t.iloc[2] == t.iloc[3]).all()
    ref = pd.read_csv(ROOT / "results/review5/mitdb_common.csv").iloc[0]
    assert t.fp.iloc[0] == ref.fp_b and t.windows.iloc[0] == ref.windows
    changed = m[both & (m.y_primary != m.y_all)]
    t.to_csv(RES / "mitdb_counts.csv")
    changed.to_csv(RES / "mitdb_label_changes.csv", index=False)
    print(t), print(changed)


def refit(df, pred, f, cfg, rep, k, feats):
    cols, tr, te = FEATURE_SETS[feats], f[:, rep] != k, f[:, rep] == k
    m = make_model("xgb", cfg["models"]["xgb"], cfg["model_seed"], n_jobs=CFG["refit"]["threads"]).fit(df.loc[tr, cols], df.y[tr])
    return {"repeat": rep, "fold": k, "features": feats, "test_windows": int(te.sum()),
            "max_imputation_diff": float(np.nanmax(np.abs(m[0].statistics_ - df.loc[tr, cols].median().to_numpy()))),
            "max_score_diff": float(np.abs(m.predict_proba(df.loc[te, cols])[:, 1] - pred.loc[te, f"xgb|{feats}|{rep}"]).max())}


def refit_folds():
    a = C5["split_audit"]
    cfg = json.loads((ROOT / a["run"]).read_text())["config"]
    df = pd.read_parquet(ROOT / a["interim"])
    df = df[df.main_rhythm != ""].reset_index(drop=True)
    pred = pd.read_parquet(ROOT / a["predictions"])
    assert (pred.record.values == df.record.values).all() and (pred.window.values == df.window.values).all()
    f = fold_map(df, cfg)
    man = pd.DataFrame(f, columns=[f"repeat_{r}" for r in range(f.shape[1])]).assign(record=df.record).groupby("record").agg(["min", "max"])
    assert all((man[c]["min"] == man[c]["max"]).all() for c in man.columns.levels[0])
    man.xs("min", axis=1, level=1).to_csv(RES / "fold_manifest.csv")
    jobs = [(r, k, s) for s in CFG["refit"]["feature_sets"] for r in range(f.shape[1]) for k in range(cfg["cv"]["n_splits"])]
    t = pd.DataFrame(Parallel(n_jobs=CFG["refit"]["workers"])(delayed(refit)(df, pred, f, cfg, *j) for j in jobs))
    t.to_csv(RES / "refit_folds.csv", index=False)
    print(t.groupby("features")[["max_imputation_diff", "max_score_diff"]].agg(["size", "max"]))
    assert len(t) == 50 and t.max_imputation_diff.max() < 1e-9 and t.max_score_diff.max() < CFG["refit"]["tolerance"]


def main():
    RES.mkdir(parents=True, exist_ok=True)
    a = C5["split_audit"]
    info = run_info(ROOT, [ROOT / p for p in (*C5["mitdb_common"].values(), a["interim"], a["predictions"])])
    mitdb_counts()
    refit_folds()
    (RES / "run_review6.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

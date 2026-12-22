"""E3-E5: metrics with record-clustered 95% CIs, from saved predictions only.

Each repeat of the cross-validation gives one out-of-fold score per window. A metric is computed per
repeat and averaged over repeats; the bootstrap resamples records (2000 draws, same draws for every
model, so differences are paired). The intervals cover which records were sampled, not retraining.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from rraf.metrics import ClusterAUC, cluster_weights, percentile_ci, summary
from rraf.runinfo import run_info

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "data/predictions"  # replaced from --config in main()


def counts_metrics(tp, fp, tn, fn):
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "ppv": tp / (tp + fp),
                "npv": tn / (tn + fn), "f1": 2 * tp / (2 * tp + fp + fn),
                "mcc": (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) * 1.0)}


def evaluate(pred_dir, tag, model, fs, cfg):
    cols = pd.read_parquet(pred_dir / f"{tag}.parquet").columns
    reps = [c for c in cols if c.rsplit("|", 1)[0] == f"{model}|{fs}"]
    extra = [c for c in ("subject", "length_s") if c in cols]
    df = pd.read_parquet(pred_dir / f"{tag}.parquet", columns=["record", "y", *extra, *reps])
    # resample subjects (MITDB 201/202 are one person); records otherwise
    rec, y, thr = (df.subject if "subject" in df else df.record).to_numpy(), df.y.to_numpy(), cfg["threshold"]
    hours_neg = (df.y == 0).sum() * (df.length_s.iloc[0] if "length_s" in df else 60) / 3600
    names, c = np.unique(rec, return_inverse=True)
    w = cluster_weights(len(names), cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
    point, boot_auc, boot_cm, pooled = [], [], [], {}
    for col in reps:
        s = df[col].to_numpy(float)
        point.append(summary(y, s, thr))
        auc = ClusterAUC(y, s, rec)
        boot_auc.append(auc(w))
        p = s >= thr
        per = np.array([np.bincount(c, m, len(names)) for m in (p & (y == 1), p & (y == 0), ~p & (y == 0), ~p & (y == 1))])
        boot_cm.append(counts_metrics(*(per @ w.T)))
    row = {"tag": tag, "model": model, "features": fs, "repeats": len(reps), "clusters": len(names), "windows": len(df),
           "af_windows": int(df.y.sum()), "false_alarms_per_hour": np.mean([p["fp"] for p in point]) / hours_neg if hours_neg else np.nan,
           **pd.DataFrame(point).mean().to_dict(), "roc_auc_sd_repeats": float(np.std([p["roc_auc"] for p in point], ddof=1)) if len(reps) > 1 else np.nan}
    boot = {"roc_auc": np.mean(boot_auc, axis=0)} | {k: np.mean([b[k] for b in boot_cm], axis=0) for k in boot_cm[0]}
    for k, v in boot.items():
        row[f"{k}_lo"], row[f"{k}_hi"] = percentile_ci(v)
    return row, boot["roc_auc"]


def calibration(df, score, y, bins=10):
    b = np.clip((score * bins).astype(int), 0, bins - 1)
    return pd.DataFrame({"bin": b, "p": score, "y": y}).groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"), observed=("y", "mean"))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    cfg = yaml.safe_load((ROOT / ap.parse_args().config).read_text())
    global PRED
    PRED = ROOT / cfg.get("predictions_dir", "data/predictions")
    res = ROOT / cfg.get("results_dir", "results")
    tags = sorted(p.stem for p in PRED.glob("*.parquet"))
    jobs = []
    for t in tags:
        cols = pd.read_parquet(PRED / f"{t}.parquet").columns
        jobs += [(t, *m.split("|")) for m in sorted({c.rsplit("|", 1)[0] for c in cols if "|" in c})]
    out = Parallel(n_jobs=8)(delayed(evaluate)(PRED, *j, cfg) for j in jobs)
    table = pd.DataFrame([r for r, _ in out])
    table.to_csv(res / "e3_e4_metrics.csv", index=False)
    boots = dict(zip(jobs, [b for _, b in out]))

    diffs = []
    for (t, m, fs), b in boots.items():
        if fs == "time" or (t, m, "time") not in boots:
            continue
        base = boots[t, m, "time"]
        pick = table.set_index(["tag", "model", "features"]).roc_auc
        lo, hi = percentile_ci(b - base)
        diffs.append({"tag": t, "model": m, "features": fs, "minus": "time",
                      "delta_auc": pick[t, m, fs] - pick[t, m, "time"], "lo": lo, "hi": hi})
    diffs = pd.DataFrame(diffs)
    diffs.to_csv(res / "e3_auc_differences.csv", index=False)

    # E5 per record + calibration, XGB on time+nonlinear, out-of-fold
    per_rec = []
    for t in [t for t in tags if not t.endswith("_holdout")]:
        df = pd.read_parquet(PRED / f"{t}.parquet")
        reps = [c for c in df if c.startswith("xgb|time+nonlinear|")]
        if not reps:  # e.g. the E12 alpha2 file holds only the reduced feature set (audit CODE-01)
            continue
        for r, g in df.groupby("record"):
            m = pd.DataFrame([summary(g.y.to_numpy(), g[c].to_numpy(float), cfg["threshold"]) for c in reps]).mean()
            per_rec.append({"tag": t, "record": r, "windows": len(g), "af_windows": int(g.y.sum()), **m.to_dict()})
        calibration(df, df[reps[0]].to_numpy(float), df.y.to_numpy()).to_csv(res / f"e4_calibration_{t}.csv")
    pd.DataFrame(per_rec).to_csv(res / "e5_per_record.csv", index=False)
    (res / "run_evaluate.json").write_text(json.dumps(run_info(ROOT, [PRED / f"{t}.parquet" for t in tags]), indent=1))

    pd.set_option("display.width", 250)
    show = ["tag", "model", "features", "roc_auc", "roc_auc_lo", "roc_auc_hi", "roc_auc_sd_repeats", "pr_auc", "brier", "sensitivity", "specificity", "ppv", "npv", "f1", "mcc"]
    print(table[show].round(4).to_string(index=False))
    print(diffs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

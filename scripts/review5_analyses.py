"""Analyses requested in review round 5. Plan: configs/review5.yaml (post hoc).

Outputs (results/review5/):
  cinc_flow.csv             CinC 2017 recordings by class through mutually exclusive, sequential exclusions (PAPER-02)
  mitdb_common.csv          primary rule vs all beats kept on the same MITDB windows, with paired differences (PAPER-01)
  mitdb_only_all_beats.csv  MITDB windows present only when all beats are kept, by record and rhythm (PAPER-01)
  excluded_time.csv         candidate time left out of the evaluation, by source (PAPER-03)
  split_audit.csv           subject-disjoint folds, rebuilt folds, imputation and one refitted fold (PAPER-04)
  release_check.csv         Table 2-3 metrics recomputed from the exported prediction package (PAPER-04)
Prediction package (local, not in git): data/release/predictions_v1/
Run: uv run python scripts/review5_analyses.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from make_flow_diagram import candidate_windows  # noqa: E402

from rraf.cinc import read_labels  # noqa: E402
from rraf.features import FEATURE_SETS  # noqa: E402
from rraf.io import record_names  # noqa: E402
from rraf.metrics import ClusterAUC, cluster_weights, percentile_ci, summary  # noqa: E402
from rraf.models import make_model  # noqa: E402
from rraf.runinfo import run_info  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/review5.yaml").read_text())
P1 = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
P2 = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
RES, REL = ROOT / CFG["results_dir"], ROOT / CFG["release_dir"]
SCORE, FS = "xgb|time+nonlinear", FEATURE_SETS["time+nonlinear"]
INTERIM = ROOT / P2["interim_dir"]
EXTERNAL = ["ext__afdb+ltafdb__mitdb__w60", "ext__afdb+ltafdb__nsrdb__w60", "ext__afdb+ltafdb__cinc2017__w30",
            "ext__afdb__ltafdb__w60", "ext__ltafdb__afdb__w60", "ext__afdb__mitdb__w60", "ext__afdb__nsrdb__w60",
            "ext__afdb__cinc2017__w30"]


# ---------------------------------------------------------------- PAPER-02
def cinc_stages():
    """One exclusion reason per recording, in the order the pipeline applies them."""
    lab = read_labels(P2["cinc2017"]["labels"])
    lab.index = "CINC2017:" + lab.index
    info = pd.read_parquet(INTERIM / "cinc2017_records.parquet")
    win = pd.read_parquet(INTERIM / "cinc2017_w30.parquet")
    d = pd.DataFrame({"label": lab}).join(info)
    assert d.duration_s.notna().all()
    has = d.index.isin(win.record.unique())
    short = d.duration_s < 30
    assert not (short & has).any()
    d["stage"] = np.select([short, ~has, d.label == "NOISY"], ["short", "no_window", "noisy"], "analysed")
    return d, win


def cinc_flow():
    d, win = cinc_stages()
    t = pd.crosstab(d.label, d.stage).reindex(index=["AFIB", "N", "O", "NOISY"], columns=["short", "no_window", "noisy", "analysed"], fill_value=0)
    t.insert(0, "recordings", t.sum(axis=1))
    kept = win[win.main_rhythm != "NOISY"]
    t["windows"] = kept.groupby("main_rhythm").size().reindex(t.index, fill_value=0)
    per = kept.groupby("record").size()
    t["recordings_with_two_windows"] = d.label[per[per == 2].index].value_counts().reindex(t.index, fill_value=0)
    t.loc["Total"] = t.sum()
    assert per.max() == 2
    assert (t.recordings == t.short + t.no_window + t.noisy + t.analysed).all()
    assert (t.windows == t.analysed + t.recordings_with_two_windows).all()
    t.to_csv(RES / "cinc_flow.csv")
    print(t)


# ---------------------------------------------------------------- PAPER-01
def counts(y, pred, cluster, names):
    """Per-cluster tp, fp, tn, fn so that a bootstrap draw is one matrix product."""
    c = pd.DataFrame({"tp": y & pred, "fp": ~y & pred, "tn": ~y & ~pred, "fn": y & ~pred}).groupby(np.asarray(cluster)).sum()
    return c.reindex(names).to_numpy(float).T


def rates(c, w):
    tp, fp, tn, fn = (w @ x for x in c)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp), "ppv": tp / (tp + fp)}


def paired(y, s_a, s_b, cluster, thr, boot):
    """Metrics of two score vectors on the same windows and labels, with paired cluster-bootstrap differences (b - a)."""
    y, names = np.asarray(y, bool), np.unique(cluster)
    w, one = cluster_weights(len(names), boot["n"], boot["seed"]), np.ones(len(names))
    est, draws = {}, {}
    for k, s in (("a", np.asarray(s_a, float)), ("b", np.asarray(s_b, float))):
        c, auc = counts(y, s >= thr, cluster, names), ClusterAUC(y, s, cluster)
        est[k] = rates(c, one) | {"roc_auc": auc()}
        draws[k] = rates(c, w) | {"roc_auc": auc(w)}
    rows = []
    for m in ("roc_auc", "sensitivity", "specificity", "ppv"):
        d = draws["b"][m] - draws["a"][m]
        r = {"metric": m, "valid_draws": int(np.isfinite(d).sum()), "delta": est["b"][m] - est["a"][m]}
        r["delta_lo"], r["delta_hi"] = percentile_ci(d)
        for k in "ab":
            r[k] = est[k][m]
            r[f"{k}_lo"], r[f"{k}_hi"] = percentile_ci(draws[k][m])
        rows.append(r)
    return pd.DataFrame(rows)


def mitdb_common():
    a, b = (pd.read_parquet(ROOT / CFG["mitdb_common"][k]) for k in ("primary", "all_beats"))
    m = a[["record", "subject", "window", "y", f"{SCORE}|0"]].merge(
        b[["record", "subject", "window", "y", "main_rhythm", f"{SCORE}|0"]], on=["record", "subject", "window"], how="outer",
        suffixes=("_primary", "_all"), indicator=True)
    assert (m._merge != "left_only").all()  # every primary window exists with all beats kept
    both = m[m._merge == "both"]
    y = both.y_primary.astype(int)
    sa, sb = both[f"{SCORE}|0_primary"], both[f"{SCORE}|0_all"]
    t = paired(y, sa, sb, both.subject.to_numpy(), CFG["threshold"], CFG["bootstrap"])
    t = t.assign(windows=len(both), af_windows=int(y.sum()), subjects=both.subject.nunique(),
                 fp_a=int(((sa >= CFG["threshold"]) & (y == 0)).sum()), fp_b=int(((sb >= CFG["threshold"]) & (y == 0)).sum()),
                 label_differs=int((both.y_primary != both.y_all).sum()))
    t.to_csv(RES / "mitdb_common.csv", index=False)
    print(t.to_string())
    o = m[m._merge == "right_only"].assign(fp=lambda q: (q[f"{SCORE}|0_all"] >= CFG["threshold"]) & (q.y_all == 0))
    g = o.groupby(["record", "subject", "main_rhythm"]).agg(windows=("fp", "size"), af_windows=("y_all", "sum"), fp=("fp", "sum")).reset_index()
    g.sort_values("windows", ascending=False).to_csv(RES / "mitdb_only_all_beats.csv", index=False)
    print(g.groupby("main_rhythm")[["windows", "af_windows", "fp"]].sum())


# ---------------------------------------------------------------- PAPER-03 / PAPER-04
def window_table():
    """Every candidate window with its status: analysed, or one exclusion reason."""
    out = []
    for db in ("afdb", "ltafdb", "mitdb", "nsrdb"):
        t = pd.read_parquet(INTERIM / f"{db}_w60.parquet").set_index(["record", "window"])
        for name in record_names(ROOT / P2["datasets_root"], db):
            rec, k = f"{db.upper()}:{name}", candidate_windows(P2, db, name, 60)
            q = pd.DataFrame({"source": db, "record": rec, "window": np.arange(k), "length_s": 60})
            r = t.loc[rec, "main_rhythm"].reindex(q.window) if rec in t.index.get_level_values(0) else pd.Series(np.nan, index=q.window)
            q["status"] = np.select([r.isna(), r.eq("")], ["fewer_than_20_valid_rr", "before_first_rhythm_label"], "analysed")
            out.append(q)
    d, win = cinc_stages()
    have = set(zip(win.record, win.window))
    for rec, r in d.iterrows():
        k = int(np.floor(r.duration_s / 30))
        q = pd.DataFrame({"source": "cinc2017", "record": rec, "window": np.arange(k), "length_s": 30})
        q["status"] = ["fewer_than_20_valid_rr" if (rec, w) not in have else "noisy_label" if r.label == "NOISY" else "analysed" for w in range(k)]
        out.append(q)
    return pd.concat(out, ignore_index=True)


def excluded_time(w):
    flow = pd.read_csv(ROOT / "results/flow_counts.csv").set_index("source")
    w = w.assign(h=w.length_s / 3600)
    n, h = (w.pivot_table(index="source", columns="status", values="h", aggfunc=f, fill_value=0) for f in ("size", "sum"))
    for s in n.index:
        assert n.loc[s].sum() == flow.loc[s, "candidate_windows"] and n.loc[s, "analysed"] == flow.loc[s, "analysed_windows"], s
    e = pd.DataFrame({"candidate_h": h.sum(axis=1), "analysed_h": h.analysed})
    e["excluded_h"] = e.candidate_h - e.analysed_h
    e.to_csv(RES / "excluded_time.csv")
    print(e)


def fold_map(df, cfg):
    """Fold of every window in every repeat, rebuilt from the seeds in the configuration."""
    out = np.full((len(df), cfg["cv"]["repeats"]), -1, dtype=int)
    for rep, seed in enumerate(cfg["cv"]["seeds"][: cfg["cv"]["repeats"]]):
        for k, (_, te) in enumerate(GroupKFold(cfg["cv"]["n_splits"], shuffle=True, random_state=seed).split(df, df.y, df.record)):
            out[te, rep] = k
    assert (out >= 0).all()
    return out


def split_audit():
    a = CFG["split_audit"]
    run = json.loads((ROOT / a["run"]).read_text())
    cfg = run["config"]
    df = pd.read_parquet(ROOT / a["interim"])
    df = df[df.main_rhythm != ""].reset_index(drop=True)
    pred = pd.read_parquet(ROOT / a["predictions"])
    assert (pred.record.values == df.record.values).all() and (pred.window.values == df.window.values).all() and (pred.y.values == df.y.values).all()
    f = fold_map(df, cfg)
    subject = (df.subject if "subject" in df else df.record).to_numpy()
    rows, saved = [], {(q["repeat"], q["fold"]): set(q["test_records"]) for q in run["folds"]}
    overlap = max(len(set(subject[f[:, r] == k]) & set(subject[f[:, r] != k])) for r in range(f.shape[1]) for k in range(cfg["cv"]["n_splits"]))
    rows.append(("largest number of subjects in both training and test set, over 25 folds", overlap, overlap == 0))
    same = sum(set(df.record[f[:, r] == k]) == saved[(r, k)] for r in range(f.shape[1]) for k in range(cfg["cv"]["n_splits"]))
    rows.append(("folds identical to the run record (of 25)", same, same == len(saved) == 25))
    mit = pd.read_parquet(INTERIM / "mitdb_w60.parquet")
    s = mit[mit.record.isin(["MITDB:201", "MITDB:202"])].groupby("record").subject.first()
    rows.append(("subject identifiers of MITDB 201 and 202", s.nunique(), len(s) == 2 and s.nunique() == 1))
    dev, ext = set(df.record), {x for e in EXTERNAL[:3] for x in pd.read_parquet(ROOT / P2["predictions_dir"] / f"{e}.parquet", columns=["record"]).record}
    rows.append(("records shared by development and MITDB, NSRDB, CinC 2017 test sets", len(dev & ext), not dev & ext))
    rep, k = a["refit"]["repeat"], a["refit"]["fold"]
    tr, te = f[:, rep] != k, f[:, rep] == k
    m = make_model("xgb", cfg["models"]["xgb"], cfg["model_seed"], n_jobs=4).fit(df.loc[tr, FS], df.y[tr])
    dm = float(np.nanmax(np.abs(m[0].statistics_ - df.loc[tr, FS].median().to_numpy())))
    rows.append((f"repeat {rep}, fold {k}: largest difference between the imputation values and the training-row medians", dm, dm < 1e-9))
    ds = float(np.abs(m.predict_proba(df.loc[te, FS])[:, 1] - pred.loc[te, f"{SCORE}|{rep}"]).max())
    rows.append((f"repeat {rep}, fold {k}: largest difference between refitted and saved test scores", ds, ds < a["tolerance"]))
    out = pd.DataFrame(rows, columns=["check", "value", "passed"])
    out.to_csv(RES / "split_audit.csv", index=False)
    print(out.to_string())
    assert out.passed.all()
    return pred, f


def release(windows, pred, f):
    """Window-level package: identifiers, subject, label, fold, score. No signals and no features."""
    REL.mkdir(parents=True, exist_ok=True)
    windows.to_csv(REL / "candidate_windows.csv.gz", index=False)
    long = []
    for r in range(f.shape[1]):
        q = pred[["record", "window", "y"]].copy()
        q.insert(1, "subject", pred.subject if "subject" in pred else pred.record)
        long.append(q.assign(repeat=r, fold=f[:, r], score=pred[f"{SCORE}|{r}"].to_numpy(), score_time_only=pred[f"xgb|time|{r}"].to_numpy()))
    pd.concat(long).to_csv(REL / "development_cv.csv.gz", index=False)
    arms = []
    for arm in ("thesis", "thesis_labelled", "ref_keep", "ref_bridge", "ref_exclude", "ref_exclude_no_afl_j"):
        p = pd.read_parquet(ROOT / f"data/predictions/{arm}.parquet")
        arms += [p[["record", "window", "y"]].assign(arm=arm, repeat=r, score=p[f"{SCORE}|{r}"]) for r in range(5)]
    pd.concat(arms).to_csv(REL / "data_definition_arms_cv.csv.gz", index=False)
    ext = []
    for tag, path in [(e, ROOT / P2["predictions_dir"] / f"{e}.parquet") for e in EXTERNAL] + \
                     [(p.stem, p) for p in sorted((ROOT / "data/predictions/review1").glob("r1_*.parquet"))]:
        p = pd.read_parquet(path)
        q = p[["record", "window", "y"]].copy()
        q.insert(1, "subject", p.subject if "subject" in p else p.record)
        ext.append(q.assign(setting=tag, score=p[f"{SCORE}|0"], score_time_only=p["xgb|time|0"] if "xgb|time|0" in p else np.nan))
    pd.concat(ext).to_csv(REL / "external.csv.gz", index=False)
    package_notes()


def package_notes():
    """README, licence notice and checksums of the package; the data files are not touched."""
    (REL / "README.md").write_text(README)
    (REL / "LICENSE.txt").write_text(LICENSE)
    files = sorted(p for p in REL.iterdir() if p.name != "SHA256SUMS.txt")
    (REL / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))


README = """# Window-level predictions (version 1)

XGBoost, 60 s windows (30 s for CinC 2017); decision threshold 0.5. Written by `scripts/review5_analyses.py`.
Authors: İsmail Işık, Damla Gürkan Kuntalp, Mehmet Kuntalp (Dokuz Eylül University, İzmir, Türkiye).
Code and models: https://github.com/mkuntalp-ops/rr-af-evaluation

- `candidate_windows.csv.gz`: every candidate window and its status (analysed, or the reason for exclusion),
  under the primary RR rule. Windows are numbered from the start of the record. The last window that contains
  a valid RR interval is not a candidate (see Methods).
- `development_cv.csv.gz`: primary arm, out-of-fold scores with repeat and fold; `score` = time + nonlinear
  features, `score_time_only` = time features.
- `data_definition_arms_cv.csv.gz`: out-of-fold scores of the other data-definition arms (Table 2), labels as
  defined in each arm.
- `external.csv.gz`: external tests and transfers (`ext__<training>__<test>`) and the all-beats tests
  (`r1_<training rule>__<test>_keep`).

`y`: 1 = AF. `subject`: unit of the bootstrap (CinC 2017: recording). `score`: predicted probability of AF.
`SHA256SUMS.txt`: checksums (`shasum -a 256 -c SHA256SUMS.txt`).

The package has no ECG signals, RR intervals or features. It reproduces the point estimates of Tables 2 and 3
of the manuscript; the confidence intervals and other tables need the analysis code.

## Licence and sources

This package is made available under the Open Data Commons Attribution License v1.0 (ODC-By 1.0):
https://opendatacommons.org/licenses/by/1-0/

It contains information from the following databases, which are made available on PhysioNet under the same
licence (licence pages read on 2026-12-22):

- MIT-BIH Atrial Fibrillation Database v1.0.0, https://doi.org/10.13026/C2MW2D
- Long Term AF Database v1.0.0, https://doi.org/10.13026/C2QG6Q
- MIT-BIH Arrhythmia Database v1.0.0, https://doi.org/10.13026/C2F305
- MIT-BIH Normal Sinus Rhythm Database v1.0.0, https://doi.org/10.13026/C2NK5R
- AF Classification from a Short Single Lead ECG Recording: The PhysioNet/Computing in Cardiology Challenge
  2017 v1.0.0, https://doi.org/10.13026/d3hm-sf11

Changes made: recordings were divided into windows; the window labels were derived from the rhythm annotations
(AFDB, LTAFDB, MITDB) or recording labels (CinC 2017), and all NSRDB windows were labelled not AF; the scores
are outputs of our models. The original databases and their creators do not endorse this package. Please also
cite the source databases when you use it.
"""

LICENSE = """Window-level predictions for RR-interval AF detection (version 1)

This package is made available under the Open Data Commons Attribution License v1.0 (ODC-By 1.0).
Full text: https://opendatacommons.org/licenses/by/1-0/

Contains information from the MIT-BIH Atrial Fibrillation Database, the Long Term AF Database, the MIT-BIH
Arrhythmia Database, the MIT-BIH Normal Sinus Rhythm Database and the PhysioNet/Computing in Cardiology
Challenge 2017 training set, which are made available under the ODC Attribution License. Links: README.md.
"""


def release_check():
    """Recompute the point estimates of Tables 2 and 3 from the exported files alone."""
    keys = ["roc_auc", "sensitivity", "specificity", "ppv", "brier"]
    t1, t2 = pd.read_csv(ROOT / "results/e3_e4_metrics.csv"), pd.read_csv(ROOT / "results/phase2/e3_e4_metrics.csv")
    pick = lambda t, tag: t[(t.tag == tag) & (t.model == "xgb") & (t.features == "time+nonlinear")].iloc[0]
    dev = pd.read_csv(REL / "development_cv.csv.gz").assign(arm="ref_exclude_labelled")
    arms = pd.concat([dev, pd.read_csv(REL / "data_definition_arms_cv.csv.gz")])
    rows = []
    for arm, q in arms.groupby("arm"):
        got = pd.DataFrame([summary(g.y, g.score.to_numpy(), CFG["threshold"]) for _, g in q.groupby("repeat")]).mean()
        rows.append({"setting": arm} | {k: abs(got[k] - pick(t1, arm)[k]) for k in keys})
    ext = pd.read_csv(REL / "external.csv.gz")
    for tag, q in ext[ext.setting.str.startswith("ext__")].groupby("setting"):
        got, ref = summary(q.y, q.score.to_numpy(), CFG["threshold"]), pick(t2, tag)
        rows.append({"setting": tag} | {k: abs(got[k] - ref[k]) for k in keys if np.isfinite(got[k]) and pd.notna(ref[k])})
    out = pd.DataFrame(rows)
    out["max_abs_diff"] = out[keys].max(axis=1)
    out.to_csv(RES / "release_check.csv", index=False)
    print(out[["setting", "max_abs_diff"]].to_string())
    assert out.max_abs_diff.max() < 1e-5


def main():
    RES.mkdir(parents=True, exist_ok=True)
    inputs = [ROOT / p for p in (*CFG["mitdb_common"].values(), CFG["split_audit"]["interim"], CFG["split_audit"]["predictions"])] + \
             [INTERIM / "cinc2017_records.parquet", INTERIM / "cinc2017_w30.parquet"]
    info = run_info(ROOT, inputs)
    cinc_flow()
    mitdb_common()
    w = window_table()
    excluded_time(w)
    pred, f = split_audit()
    release(w, pred, f)
    release_check()
    (RES / "run_review5.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

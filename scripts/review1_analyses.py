"""Analyses requested in reviewer round 1. Plan: configs/review1.yaml.

Outputs (results/review1/):
  m1_keep_metrics.csv          MITDB/NSRDB with all beats kept: primary model and keep-trained model
  m1_lost_windows.csv          windows the primary (exclude) rule loses, by database and rhythm
  m1_lost_windows_by_record.csv
  m1_keep_clinical.csv         calibration and alarm episodes for the keep settings
  m2_common_set.csv            data-definition arms on one common window set, paired vs the primary arm
  m4_calibration_sensitivity.csv  CITL by clipping, O/E, prior-shift corrected operating point
  m5_episode_sensitivity.csv   alarm-episode definitions
  m6_expected_ppv.csv          PPV expected from prevalence alone; AF-positive subjects per test set
  r3_episode_concentration.csv share of false-alarm episodes from the top 10% of subjects
  r2_*.csv                     checks requested in reviewer round 2 (lost-window reconciliation, MITDB label
                               changes and false positives per record, calibration bins with n and CI)
Run: uv run python scripts/review1_analyses.py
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
import evaluate as ev  # noqa: E402
import phase3_clinical as clin  # noqa: E402
import phase3_stats as st  # noqa: E402

from rraf.dataset import wfdb_record_table  # noqa: E402
from rraf.features import FEATURE_SETS  # noqa: E402
from rraf.io import load_record, record_names  # noqa: E402
from rraf.rr import build_rr  # noqa: E402
from rraf.metrics import cluster_weights, percentile_ci  # noqa: E402
from rraf.models import make_model  # noqa: E402
from rraf.runinfo import run_info  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/review1.yaml").read_text())
P2 = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
P3 = yaml.safe_load((ROOT / "configs/phase3.yaml").read_text())
RES, INT, PRED = (ROOT / CFG[k] for k in ("results_dir", "interim_dir", "predictions_dir"))
SCORE = "xgb|time+nonlinear"
FS = FEATURE_SETS["time+nonlinear"]
META = ["record", "subject", "db", "window", "y", "length_s", "main_rhythm", "n_ectopic_ref"]


def labelled(df):
    return df[df.main_rhythm != ""].reset_index(drop=True)


# ---------------------------------------------------------------- R1-M1
def keep_table(db):
    w = P2["window"] | {"length_s": 60}
    names = record_names(ROOT / P2["datasets_root"], db)
    parts = Parallel(n_jobs=8)(delayed(wfdb_record_table)(ROOT / P2["datasets_root"], db, n, "atr", "keep", w,
                                                          P2["default_rhythm"].get(db)) for n in names)
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    df["y"] = (df.af_fraction >= P2["window"]["af_threshold"]).astype(int)
    df["length_s"] = 60
    return df


def fit(train):
    m = make_model("xgb", P2["models"]["xgb"], CFG["model_seed"], n_jobs=8)
    m.fit(train[FS], train.y)
    return m


def m1():
    INT.mkdir(parents=True, exist_ok=True)
    tests = {db: labelled(keep_table(db)) for db in CFG["m1"]["test"]}
    for db, t in tests.items():
        t.to_parquet(INT / f"{db}_w60_keep.parquet")
    models = {"primary": fit(labelled(pd.read_parquet(ROOT / CFG["m1"]["primary_training_data"]))),
              "keep": fit(labelled(pd.read_parquet(ROOT / CFG["m1"]["keep_training_data"])))}
    rows, clin_rows, tags = [], [], []
    for mname, m in models.items():
        for db, t in tests.items():
            tag = f"r1_{mname}__{db}_keep"
            out = t[[c for c in META if c in t]].copy()
            out[f"{SCORE}|0"] = m.predict_proba(t[FS])[:, 1].astype("f4")
            out.to_parquet(PRED / f"{tag}.parquet")
            tags.append(tag)
            r, _ = ev.evaluate(PRED, tag, "xgb", "time+nonlinear", P2)
            rows.append(r | {"model_trained_with": mname, "test": db})
            c, _, _ = clin.setting(str((PRED / f"{tag}.parquet").relative_to(ROOT)), P3)
            clin_rows.append(c)
    pd.DataFrame(rows).to_csv(RES / "m1_keep_metrics.csv", index=False)
    pd.DataFrame(clin_rows).to_csv(RES / "m1_keep_clinical.csv", index=False)

    # windows lost to the exclude rule: present with all beats kept, absent with the primary rule
    keep_dev = pd.read_parquet(ROOT / CFG["m1"]["keep_training_data"])
    lost, by_rec = [], []
    for db in ("afdb", "ltafdb", "mitdb", "nsrdb"):
        k = tests[db] if db in tests else labelled(keep_dev[keep_dev.db == db])
        e = labelled(pd.read_parquet(ROOT / P2["interim_dir"] / f"{db}_w60.parquet"))
        key = lambda d: d.record + "#" + d.window.astype(str)
        gone = k[~key(k).isin(set(key(e)))]
        g = gone.groupby("main_rhythm").agg(windows=("y", "size"), af_windows=("y", "sum"),
                                            median_ectopic=("n_ectopic_ref", "median")).reset_index()
        g.insert(0, "db", db)
        lost.append(g.assign(kept_windows_all_beats=len(k), lost_total=len(gone)))
        r = gone.groupby("record").size().rename("lost").reset_index()
        by_rec.append(r.assign(db=db, windows_all_beats=r.record.map(k.groupby("record").size())))
    pd.concat(lost).to_csv(RES / "m1_lost_windows.csv", index=False)
    pd.concat(by_rec).sort_values("lost", ascending=False).to_csv(RES / "m1_lost_windows_by_record.csv", index=False)
    return [INT / f"{db}_w60_keep.parquet" for db in tests]


# ---------------------------------------------------------------- R1-M2
def m2():
    arms, ref = CFG["m2"]["arms"], CFG["m2"]["reference"]
    data = {a: pd.read_parquet(ROOT / "data/predictions" / f"{a}.parquet") for a in arms}
    key = lambda d: d.record + "#" + d.window.astype(str)
    common = set.intersection(*(set(key(d)) for d in data.values()))
    base = data[ref][key(data[ref]).isin(common)].sort_values(["record", "window"]).reset_index(drop=True)
    df = base[["record", "window", "y"]].copy()
    own_label_diff = {}
    for a, d in data.items():
        d = d[key(d).isin(common)].sort_values(["record", "window"]).reset_index(drop=True)
        assert (d.record.values == df.record.values).all() and (d.window.values == df.window.values).all()
        own_label_diff[a] = int((d.y.values != df.y.values).sum())
        for c in [c for c in d if c.rsplit("|", 1)[0] == CFG["m2"]["score"]]:
            df[f"{a}::{c}"] = d[c].values
    cfg = {"bootstrap": CFG["bootstrap"]}
    rows = []
    for a in arms:
        cols = [c for c in df if c.startswith(f"{a}::")]
        pt = pd.DataFrame([{k: v for k, v in ev.summary(df.y.values, df[c].values.astype(float), CFG["threshold"]).items()}
                           for c in cols]).mean()
        r = {"arm": a, "windows": len(df), "subjects": df.record.nunique(), "af_windows": int(df.y.sum()),
             "own_label_differs": own_label_diff[a], "arm_windows_total": len(data[a]),
             "arm_subjects_total": data[a].record.nunique(), "auc": pt.roc_auc,
             "sensitivity": pt.sensitivity, "specificity": pt.specificity, "brier": pt.brier}
        if a != ref:
            c = st.contrast(df, f"{a}::{CFG['m2']['score']}", f"{ref}::{CFG['m2']['score']}", "arm minus reference", cfg, 0.005)
            r |= {"delta_vs_reference": c["delta"], "lo95": c["lo95"], "hi95": c["hi95"], "p_two_sided": c["p_two_sided"]}
        rows.append(r)
    missing = sorted(set(data[ref].record) - set(df.record))
    out = pd.DataFrame(rows).assign(subjects_missing_from_common=";".join(missing))
    out.to_csv(RES / "m2_common_set.csv", index=False)
    return [ROOT / "data/predictions" / f"{a}.parquet" for a in arms]


# ---------------------------------------------------------------- R1-M4
def logit(p, eps):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def m4():
    rows = []
    for path in P3["e13"]["settings"]:
        tag = Path(path).stem
        df = pd.read_parquet(ROOT / path)
        s, y = df[f"{SCORE}|0"].to_numpy(float), df.y.to_numpy(int)
        if y.sum() == 0:
            continue
        r = {"tag": tag, "prevalence": y.mean(), "mean_p": s.mean(), "o_e": y.mean() / s.mean(),
             "share_p_below_1e-3": float((s < 1e-3).mean()), "share_p_above_0.999": float((s > 0.999).mean())}
        for eps in CFG["m4"]["clips"]:
            r[f"citl_clip_{eps:g}"] = clin.logistic(logit(s, eps), y, np.ones(len(y)), offset_only=True)[0]
        run = ROOT / P2["results_dir"] / f"run_{tag}.json"
        if run.exists():  # external: training prevalence from the run record
            pi_d = json.loads(run.read_text())["af_train"]
            shift = np.log(y.mean() / (1 - y.mean())) - np.log(pi_d / (1 - pi_d))
            s2 = 1 / (1 + np.exp(-(logit(s, 1e-6) + shift)))
            m = ev.summary(y, s2, CFG["threshold"])
            r |= {"train_prevalence": pi_d, "logit_shift": shift, "corrected_sensitivity": m["sensitivity"],
                  "corrected_specificity": m["specificity"], "corrected_ppv": m["ppv"],
                  "corrected_citl": clin.logistic(logit(s2, 1e-6), y, np.ones(len(y)), offset_only=True)[0]}
            m0 = ev.summary(y, s, CFG["threshold"])
            r |= {"sensitivity": m0["sensitivity"], "specificity": m0["specificity"], "ppv": m0["ppv"]}
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES / "m4_calibration_sensitivity.csv", index=False)


# ---------------------------------------------------------------- R1-m5
def runs(d, flag, adjacent_by_index):
    d = d.assign(f=flag).sort_values(["record", "window"])
    same = d.record == d.record.shift()
    prev = d.f.shift(fill_value=False) & same
    if adjacent_by_index:
        prev &= d.window == d.window.shift() + 1
    return (d.f & ~prev).groupby(d.record).sum()


def m5():
    rows = []
    b = CFG["m5"]["boundary_windows"]
    for path in P3["e13"]["settings"]:
        tag = Path(path).stem
        df = pd.read_parquet(ROOT / path).sort_values(["record", "window"]).reset_index(drop=True)
        fp = (df[f"{SCORE}|0"] >= CFG["threshold"]) & (df.y == 0)
        # FP window within b windows of an AF window of the same record
        af = df[df.y == 1]
        near = pd.Series(False, index=df.index)
        for k in range(-b, b + 1):
            if k:
                near |= (df.record + "#" + (df.window + k).astype(str)).isin(set(af.record + "#" + af.window.astype(str)))
        length = float(df.length_s.iloc[0]) if "length_s" in df else 60.0
        cluster = (df.subject if "subject" in df else df.record)
        rec2cl = pd.Series(cluster.values, index=df.record).groupby(level=0).first()
        hours = ((df.y == 0).groupby(df.record).sum() * length / 3600)
        variants = {"as_reported": runs(df, fp, True), "merged_across_gaps": runs(df, fp, False),
                    "without_af_boundary": runs(df, fp & ~near, True)}
        # episodes (as reported) that contain at least one FP window next to AF
        same = df.record == df.record.shift()
        start = fp & ~(fp.shift(fill_value=False) & same & (df.window == df.window.shift() + 1))
        ep_id = start.cumsum().where(fp)
        touching_ids = ep_id[fp & near].nunique()
        names = np.unique(cluster)
        w = cluster_weights(len(names), CFG["bootstrap"]["n"], CFG["bootstrap"]["seed"])
        r = {"tag": tag, "fp_windows": int(fp.sum()), "fp_windows_near_af": int((fp & near).sum())}
        for v, ep in variants.items():
            by = pd.DataFrame({"ep": ep.reindex(hours.index, fill_value=0), "h": hours, "c": rec2cl.reindex(hours.index)}) \
                .groupby("c").sum().reindex(names, fill_value=0)
            rate = lambda wt: 24 * (wt @ by.ep.to_numpy()) / (wt @ by.h.to_numpy())
            lo, hi = percentile_ci(rate(w))
            per = 24 * by.ep / by.h.replace(0, np.nan)
            r |= {f"{v}_per_24h": rate(np.ones(len(names))), f"{v}_lo": lo, f"{v}_hi": hi,
                  f"{v}_subject_q1": per.quantile(0.25), f"{v}_subject_median": per.median(),
                  f"{v}_subject_q3": per.quantile(0.75)}
        r["episodes_total"] = int(variants["as_reported"].sum())
        r["episodes_with_window_next_to_af"] = int(touching_ids)
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES / "m5_episode_sensitivity.csv", index=False)


# ---------------------------------------------------------------- R1-M6
def m6():
    m1_ = pd.read_csv(ROOT / "results/e3_e4_metrics.csv")
    m2_ = pd.read_csv(ROOT / "results/phase2/e3_e4_metrics.csv")
    pick = lambda t, tag: t[(t.tag == tag) & (t.model == "xgb") & (t.features == "time+nonlinear")].iloc[0]
    ref = {60: pick(m1_, "ref_exclude_labelled"), 30: pick(m2_, "dev_w30_labelled")}
    rows = []
    for tag, L in [("ext__afdb+ltafdb__mitdb__w60", 60), ("ext__afdb+ltafdb__cinc2017__w30", 30)]:
        obs = pick(m2_, tag)
        d = pd.read_parquet(ROOT / P2["predictions_dir"] / f"{tag}.parquet")
        cl = d.subject if "subject" in d else d.record
        pi = d.y.mean()
        se, sp = ref[L].sensitivity, ref[L].specificity
        rows.append({"tag": tag, "prevalence": pi, "dev_cv_sensitivity": se, "dev_cv_specificity": sp,
                     "expected_ppv": se * pi / (se * pi + (1 - sp) * (1 - pi)), "observed_ppv": obs.ppv,
                     "observed_ppv_lo": obs.ppv_lo, "observed_ppv_hi": obs.ppv_hi,
                     "subjects": cl.nunique(), "af_positive_subjects": int(d.groupby(cl).y.max().sum())})
    pd.DataFrame(rows).to_csv(RES / "m6_expected_ppv.csv", index=False)


# ---------------------------------------------------------------- reviewer round 2 (docs/reviews/review_round2.md)
def candidate_count(db, name):
    """Windows on the record clock up to the last valid RR under the primary rule (as in make_flow_diagram.py)."""
    rec = load_record(ROOT / P2["datasets_root"], db, name, P2["sources"][db], P2["default_rhythm"].get(db))
    s = build_rr(rec, P2["ectopy"], P2["window"]["rr_min"], P2["window"]["rr_max"])
    return int(np.floor(s.t_end[-1] / 60)) if len(s.rr) else 0


def r2():
    key = lambda d: d.record + "#" + d.window.astype(str)
    # R2-m4: reconcile windows lost to the exclusion rule with the flow diagram
    keep_dev = pd.read_parquet(ROOT / CFG["m1"]["keep_training_data"])
    rows = []
    for db in ("mitdb", "ltafdb"):
        k = labelled(pd.read_parquet(INT / f"{db}_w60_keep.parquet")) if db == "mitdb" else labelled(keep_dev[keep_dev.db == db])
        e = pd.read_parquet(ROOT / P2["interim_dir"] / f"{db}_w60.parquet")
        gone = k[~key(k).isin(set(key(e)))]
        cand = {r: candidate_count(db, r.split(":")[1]) for r in gone.record.unique()}
        no_rr = gone.record.map(cand) == 0
        beyond = ~no_rr & (gone.window >= gone.record.map(cand))
        rows.append({"db": db, "lost_labelled": len(gone), "record_without_valid_rr": int(no_rr.sum()),
                     "beyond_last_valid_rr": int(beyond.sum()), "candidate_lt20_rr": int((~no_rr & ~beyond).sum())})
    pd.DataFrame(rows).to_csv(RES / "r2_lost_window_reconciliation.csv", index=False)

    # R2-m5 / question 3: label changes between the all-beats and primary MITDB windows
    k = pd.read_parquet(PRED / "r1_primary__mitdb_keep.parquet")
    e = pd.read_parquet(ROOT / P2["predictions_dir"] / "ext__afdb+ltafdb__mitdb__w60.parquet")
    both = k.assign(key=key(k)).merge(e.assign(key=key(e))[["key", "y", f"{SCORE}|0"]], on="key", suffixes=("", "_primary"))
    pd.DataFrame([{"common_windows": len(both), "label_differs": int((both.y != both.y_primary).sum()),
                   "af_to_nonaf": int(((both.y_primary == 1) & (both.y == 0)).sum()),
                   "nonaf_to_af": int(((both.y_primary == 0) & (both.y == 1)).sum()),
                   "af_all_beats": int(k.y.sum()), "af_primary": int(e.y.sum()),
                   "windows_all_beats": len(k), "windows_primary": len(e),
                   "prevalence_all_beats": k.y.mean(), "prevalence_primary": e.y.mean()}]
                 ).to_csv(RES / "r2_mitdb_label_changes.csv", index=False)

    # question 2: MITDB false positives per record, all beats vs primary rule (primary model)
    fp = lambda d: ((d[f"{SCORE}|0"] >= CFG["threshold"]) & (d.y == 0)).groupby(d.record).sum()
    nonaf = lambda d: (d.y == 0).groupby(d.record).sum()
    t = pd.DataFrame({"fp_all_beats": fp(k), "nonaf_all_beats": nonaf(k), "fp_primary": fp(e), "nonaf_primary": nonaf(e)})
    t = t.fillna(0).astype(int).assign(main_rhythm=k.groupby("record").main_rhythm.agg(lambda r: r.value_counts().index[0]))
    t.sort_values("fp_all_beats", ascending=False).to_csv(RES / "r2_mitdb_fp_by_record.csv")

    # R2-m8: calibration bins with n and subject-clustered bootstrap 95% CI of the observed AF fraction
    nb = P3["e13"]["calibration_bins"]
    rel = []
    for path in P3["e13"]["settings"]:
        df = pd.read_parquet(ROOT / path)
        s, y = df[f"{SCORE}|0"].to_numpy(float), df.y.to_numpy(int)
        if y.sum() == 0:
            continue
        cl = (df.subject if "subject" in df else df.record).to_numpy()
        names, ci = np.unique(cl, return_inverse=True)
        w = cluster_weights(len(names), CFG["bootstrap"]["n"], CFG["bootstrap"]["seed"])
        b = np.clip((s * nb).astype(int), 0, nb - 1)
        for j in range(nb):
            m = b == j
            if not m.any():
                continue
            n_c = np.bincount(ci[m], minlength=len(names))
            y_c = np.bincount(ci[m], weights=y[m], minlength=len(names))
            with np.errstate(invalid="ignore", divide="ignore"):
                frac = (w @ y_c) / (w @ n_c)
            lo, hi = percentile_ci(frac)  # draws with no window in the bin are undefined and dropped
            rel.append({"tag": Path(path).stem, "bin": j, "n": int(m.sum()), "subjects": int((n_c > 0).sum()),
                        "mean_p": s[m].mean(), "observed": y[m].mean(), "lo": lo, "hi": hi,
                        "valid_draws": int(np.isfinite(frac).sum())})
    pd.DataFrame(rel).to_csv(RES / "r2_reliability_ci.csv", index=False)


# ---------------------------------------------------------------- reviewer round 3 (docs/reviews/review_round3.md)
def r3():
    """Concentration of false-alarm episodes across subjects (as-reported episode definition)."""
    rows = []
    for path in P3["e13"]["settings"]:
        df = pd.read_parquet(ROOT / path)
        fp = (df[f"{SCORE}|0"] >= CFG["threshold"]) & (df.y == 0)
        ep = runs(df, fp, True)
        cl = (df.subject if "subject" in df else df.record)
        rec2cl = pd.Series(cl.values, index=df.record).groupby(level=0).first()
        per = ep.groupby(rec2cl.reindex(ep.index).values).sum().reindex(rec2cl.unique(), fill_value=0)
        # audit CODE-02: only subjects with non-AF time can raise a false alarm; rank and count among them
        nonaf = (df.y == 0).groupby(df.record.map(rec2cl)).sum().reindex(per.index, fill_value=0)
        n_all = len(per)
        per = per[nonaf > 0].sort_values(ascending=False)
        k = int(np.ceil(0.1 * len(per)))
        rows.append({"tag": Path(path).stem, "subjects": n_all, "subjects_at_risk": len(per),
                     "subjects_with_episode": int((per > 0).sum()),
                     "episodes": int(per.sum()), "top10pct_subjects": k,
                     "top10pct_share": per.iloc[:k].sum() / per.sum() if per.sum() else np.nan})
    pd.DataFrame(rows).to_csv(RES / "r3_episode_concentration.csv", index=False)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    info = run_info(ROOT, [ROOT / p for p in P3["e13"]["settings"]])
    inputs = m1()
    inputs += m2()
    m4()
    m5()
    m6()
    r2()
    r3()
    (RES / "run_review1.json").write_text(json.dumps(info | {"extra_inputs": [str(p.relative_to(ROOT)) for p in inputs]}, indent=1))
    pd.set_option("display.width", 250)
    for f in sorted(RES.glob("*.csv")):
        print(f"\n== {f.name}")
        print(pd.read_csv(f).round(4).head(20).to_string(index=False))


if __name__ == "__main__":
    main()

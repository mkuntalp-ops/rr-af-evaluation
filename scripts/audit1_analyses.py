"""Analyses requested by the external code audit of commit 30acd67. Plan: configs/audit1.yaml (post hoc).

Outputs (results/audit1/):
  gap_prevalence.csv        windows whose RR series has a time gap left by an excluded interval (CODE-05)
  gap_feature_change.csv    relative change of the five successive-difference features in those windows
  gap_sensitivity.csv       XGBoost with gap-aware features vs as published: CV and AFDB+LTAFDB -> MITDB
  gap_contrasts.csv         paired subject-clustered AUC differences (gap-aware minus as published; primary contrast)
  last_window.csv           complete 60 s windows lost by the 'drop the last window' rule (CODE-08)
  dfa_a2_missing_w30.csv    DFA alpha2 missingness in 30 s windows (CODE-09)
  cinc2017_SHA256SUMS.txt   SHA-256 of the CinC 2017 label file and waveforms (CODE-09)
Run: uv run python scripts/audit1_analyses.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
import yaml
from joblib import Parallel, delayed
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate as ev  # noqa: E402
import phase3_stats as st  # noqa: E402

from rraf.features import FEATURE_SETS  # noqa: E402
from rraf.io import load_record, record_names  # noqa: E402
from rraf.models import make_model  # noqa: E402
from rraf.rr import build_rr, window  # noqa: E402
from rraf.runinfo import run_info  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/audit1.yaml").read_text())
P2 = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
RES, PRED = ROOT / CFG["results_dir"], ROOT / CFG["predictions_dir"]
GAP = CFG["gap_sensitivity"]
DIFF_FEATURES = ["rmssd", "pnn50", "sd1", "sd2", "sd1_sd2"]


def adjacent_pairs(t_end, rr, tol):
    """True for successive intervals that share a beat (no excluded interval between them)."""
    return np.abs((t_end[1:] - rr[1:]) - t_end[:-1]) < tol


def gap_aware(t_end, rr, tol):
    """The five successive-difference features from adjacent pairs only, plus the gap count."""
    adj = adjacent_pairs(t_end, rr, tol)
    d = np.diff(rr)[adj]
    var_rr = np.var(rr, ddof=1)
    out = {"n_pairs": len(adj), "n_gaps": int((~adj).sum())}
    if len(d) < 2:
        return out | dict.fromkeys(DIFF_FEATURES, np.nan)
    var_d = np.var(d, ddof=1)
    sd1, sd2 = np.sqrt(var_d / 2), np.sqrt(max(2 * var_rr - var_d / 2, 0.0))
    return out | {"rmssd": np.sqrt(np.mean(d**2)), "pnn50": 100 * np.mean(np.abs(d) > 0.05), "sd1": sd1, "sd2": sd2,
                  "sd1_sd2": sd1 / sd2 if sd2 > 0 else np.nan}


def record_gap_features(db, name):
    """Rebuild the Phase 2 60 s windows of one record exactly and add the gap-aware features."""
    rec = load_record(ROOT / P2["datasets_root"], db, name, P2["sources"][db], P2["default_rhythm"].get(db))
    w = P2["window"]
    s = build_rr(rec, P2["ectopy"], w["rr_min"], w["rr_max"])
    if len(s.rr) == 0:
        return pd.DataFrame()
    win = window(s, 60, w["min_rr"])
    rows = [{"record": rec.key, "window": i, **{f"{k}_gap": v for k, v in gap_aware(s.t_end[a:b], s.rr[a:b], GAP["adjacency_tolerance_s"]).items()}}
            for i, a, b in zip(win.index, win.start, win.stop)]
    return pd.DataFrame(rows)


def with_gap_features(path, dbs):
    df = pd.read_parquet(ROOT / path)
    jobs = [(db, n) for db in dbs for n in record_names(ROOT / P2["datasets_root"], db)]
    g = pd.concat(Parallel(n_jobs=8)(delayed(record_gap_features)(*j) for j in jobs), ignore_index=True)
    out = df.merge(g, on=["record", "window"], how="left", validate="one_to_one")
    assert out[[f"{f}_gap" for f in ("n_pairs", "n_gaps")]].notna().all().all(), "window not rebuilt"
    assert (out.n_pairs_gap == out.n_rr - 1).all()
    # without a gap the gap-aware features must equal the published ones (checks the rebuild)
    clean = out.n_gaps_gap == 0
    for f in DIFF_FEATURES:
        a, b = out.loc[clean, f].to_numpy(float), out.loc[clean, f"{f}_gap"].to_numpy(float)
        assert np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True), f
    return out


def labelled(df):
    return df[df.main_rhythm != ""].reset_index(drop=True)


def swap(df):
    """Feature table with the five successive-difference features replaced by their gap-aware values."""
    return df.assign(**{f: df[f"{f}_gap"] for f in DIFF_FEATURES})


def gap_sensitivity():
    dev = labelled(with_gap_features(GAP["development"], ["afdb", "ltafdb"]))
    mit = labelled(with_gap_features(GAP["external"]["test"], ["mitdb"]))
    rows = []
    for name, d in (("development", dev), ("mitdb", mit)):
        for db, g in d.groupby("db"):
            has = g.n_gaps_gap > 0
            rows.append({"set": name, "db": db, "windows": len(g), "windows_with_gap": int(has.sum()),
                         "share_windows_with_gap": has.mean(), "share_pairs_across_gap": g.n_gaps_gap.sum() / g.n_pairs_gap.sum()})
    pd.DataFrame(rows).to_csv(RES / "gap_prevalence.csv", index=False)
    ch = []
    for name, d in (("development", dev), ("mitdb", mit)):
        g = d[d.n_gaps_gap > 0]
        for f in DIFF_FEATURES:
            rel = (g[f] - g[f"{f}_gap"]).abs() / g[f"{f}_gap"].abs()
            rel = rel[np.isfinite(rel)]
            ch.append({"set": name, "feature": f, "windows": len(rel), "median_rel_change": rel.median(),
                       "p95_rel_change": rel.quantile(0.95)})
    pd.DataFrame(ch).to_csv(RES / "gap_feature_change.csv", index=False)

    # 5x5 CV on the published folds, XGBoost with fixed settings
    orig = pd.read_parquet(ROOT / GAP["original_predictions"])
    assert (orig.record.values == dev.record.values).all() and (orig.window.values == dev.window.values).all()
    folds = json.loads((ROOT / GAP["folds_from"]).read_text())["folds"]
    dg = swap(dev)
    out = orig[["record", "subject", "db", "window", "y", "length_s"]].copy()
    for rep, seed in enumerate(P2["cv"]["seeds"][: P2["cv"]["repeats"]]):
        cv = GroupKFold(P2["cv"]["n_splits"], shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(dg, dg.y, dg.record)):
            f = next(x for x in folds if x["repeat"] == rep and x["fold"] == k)
            assert sorted(set(dg.record.iloc[te])) == f["test_records"], "folds differ from the published run"
            for fs in ("time", "time+nonlinear"):
                m = make_model("xgb", P2["models"]["xgb"], P2["model_seed"], n_jobs=8)
                m.fit(dg[FEATURE_SETS[fs]].iloc[tr], dg.y.iloc[tr])
                col = f"xgbgap|{fs}|{rep}"
                if col not in out:
                    out[col] = np.float32(np.nan)
                out.iloc[te, out.columns.get_loc(col)] = m.predict_proba(dg[FEATURE_SETS[fs]].iloc[te])[:, 1].astype("f4")
    for c in orig.columns:
        if c.startswith("xgb|time|") or c.startswith("xgb|time+nonlinear|"):
            out[c] = orig[c]
    PRED.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PRED / "dev_w60_labelled_gapaware.parquet")

    # development model on all windows -> MITDB
    eo = pd.read_parquet(ROOT / GAP["external"]["original_predictions"])
    assert (eo.record.values == mit.record.values).all() and (eo.window.values == mit.window.values).all()
    ext = eo[["record", "subject", "db", "window", "y"] + [c for c in ("length_s",) if c in eo]].copy()
    for fs in ("time", "time+nonlinear"):
        m = make_model("xgb", P2["models"]["xgb"], P2["model_seed"], n_jobs=8)
        m.fit(dg[FEATURE_SETS[fs]], dg.y)
        ext[f"xgbgap|{fs}|0"] = m.predict_proba(swap(mit)[FEATURE_SETS[fs]])[:, 1].astype("f4")
        ext[f"xgb|{fs}|0"] = eo[f"xgb|{fs}|0"]
    ext.to_parquet(PRED / "mitdb_w60_labelled_gapaware.parquet")

    metrics, contrasts = [], []
    boot = {"bootstrap": CFG["bootstrap"]}
    for tag in ("dev_w60_labelled_gapaware", "mitdb_w60_labelled_gapaware"):
        df = pd.read_parquet(PRED / f"{tag}.parquet")
        for model in ("xgb", "xgbgap"):
            for fs in ("time", "time+nonlinear"):
                r, _ = ev.evaluate(PRED, tag, model, fs, {"threshold": CFG["threshold"], **boot})
                metrics.append(r | {"features_rule": "gap-aware" if model == "xgbgap" else "as published"})
        for fs in ("time", "time+nonlinear"):
            contrasts.append(st.contrast(df, f"xgbgap|{fs}", f"xgb|{fs}", f"{tag}: {fs}, gap-aware minus as published", boot, CFG["margin_auc"]))
        for model in ("xgb", "xgbgap"):
            contrasts.append(st.contrast(df, f"{model}|time+nonlinear", f"{model}|time", f"{tag}: {model}, time+nonlinear minus time", boot, CFG["margin_auc"]))
    pd.DataFrame(metrics).to_csv(RES / "gap_sensitivity.csv", index=False)
    pd.DataFrame(contrasts).to_csv(RES / "gap_contrasts.csv", index=False)


def last_window_one(db, name):
    root = ROOT / P2["datasets_root"]
    rec = load_record(root, db, name, P2["sources"][db], P2["default_rhythm"].get(db))
    hdr = wfdb.rdheader(str(root / db / name))
    dur = hdr.sig_len / hdr.fs
    w = P2["window"]
    s = build_rr(rec, P2["ectopy"], w["rr_min"], w["rr_max"])
    if len(s.rr) == 0:
        return None
    idx = np.floor(s.t_end / 60).astype(int)
    last = idx[-1]
    n_last = int((idx == last).sum())
    return {"db": db, "record": rec.key, "duration_s": dur, "last_window": int(last), "rr_in_last": n_last,
            "complete": (last + 1) * 60 <= dur + 1e-9, "would_qualify": n_last >= w["min_rr"]}


def last_window():
    jobs = [(db, n) for db in CFG["last_window"]["databases"] for n in record_names(ROOT / P2["datasets_root"], db)]
    t = pd.DataFrame([r for r in Parallel(n_jobs=8)(delayed(last_window_one)(*j) for j in jobs) if r])
    t.to_csv(RES / "last_window_by_record.csv", index=False)
    lost = t[t.complete & t.would_qualify]
    t.groupby("db").agg(records=("record", "size"), complete_last_window=("complete", "sum")).join(
        lost.groupby("db").agg(complete_windows_lost=("record", "size"), records_lost=("record", lambda r: ", ".join(r)))
    ).fillna({"complete_windows_lost": 0}).to_csv(RES / "last_window.csv")


def dfa_a2_w30():
    rows = []
    for name, path in (("development 30 s", "data/interim/phase2/dev_w30.parquet"), ("CinC 2017 30 s", "data/interim/phase2/cinc2017_w30.parquet")):
        df = pd.read_parquet(ROOT / path)
        if "main_rhythm" in df and name.startswith("development"):
            df = labelled(df)
        if name.startswith("CinC"):  # the analysed CinC set: recordings labelled noisy excluded, as in run_external.load
            df = df[df.main_rhythm != "NOISY"]
        for cls, g in (("all", df), ("non-AF", df[df.y == 0]), ("AF", df[df.y == 1])):
            rows.append({"set": name, "class": cls, "windows": len(g), "dfa_a2_defined": int(g.dfa_a2.notna().sum()),
                         "dfa_a2_missing_share": g.dfa_a2.isna().mean()})
    pd.DataFrame(rows).to_csv(RES / "dfa_a2_missing_w30.csv", index=False)


def cinc_checksums():
    label = Path(P2["cinc2017"]["labels"])
    files = [label] + sorted(Path(P2["cinc2017"]["root"]).glob("*.hea")) + sorted(Path(P2["cinc2017"]["root"]).glob("*.mat"))
    lines = [f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name if f != label else 'REFERENCE.csv'}" for f in files]
    (ROOT / CFG["cinc_checksums"]["out"]).write_text("\n".join(lines) + "\n")
    return len(files)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    info = run_info(ROOT, [ROOT / GAP["development"], ROOT / GAP["external"]["test"], ROOT / GAP["original_predictions"],
                           ROOT / GAP["external"]["original_predictions"]])
    n_files = cinc_checksums()
    dfa_a2_w30()
    last_window()
    gap_sensitivity()
    (RES / "run_audit1.json").write_text(json.dumps(info | {"cinc_files_hashed": n_files}, indent=1))
    for f in ("gap_prevalence", "gap_feature_change", "gap_sensitivity", "gap_contrasts", "last_window", "dfa_a2_missing_w30"):
        t = pd.read_csv(RES / f"{f}.csv")
        if f == "gap_sensitivity":
            t = t[["tag", "model", "features", "roc_auc", "roc_auc_lo", "roc_auc_hi", "sensitivity", "specificity", "ppv"]]
        if f == "gap_contrasts":
            t = t[["contrast", "delta", "lo95", "hi95", "lo90", "hi90", "p_two_sided", "valid_draws"]]
        print(f, t.round(4).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()

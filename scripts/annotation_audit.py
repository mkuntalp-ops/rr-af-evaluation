"""E1: what the beat and rhythm annotation files contain, and how far detector beats are from reference beats."""

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from rraf.io import BEAT_SYMBOLS, ECTOPIC_SYMBOLS, load_record, record_names

ROOT = Path(__file__).resolve().parents[1]
TOL_S = 0.15  # usual beat-matching tolerance (ANSI/AAMI EC57)


def match(ref, test, tol):
    """One-to-one matching by mutual nearest neighbour within tol (samples)."""
    if len(ref) == 0 or len(test) == 0:
        return 0
    near = lambda a, b: np.where(  # noqa: E731
        np.abs(a - b[np.clip(np.searchsorted(b, a) - 1, 0, len(b) - 1)])
        <= np.abs(a - b[np.clip(np.searchsorted(b, a), 0, len(b) - 1)]),
        np.clip(np.searchsorted(b, a) - 1, 0, len(b) - 1), np.clip(np.searchsorted(b, a), 0, len(b) - 1))
    r2t, t2r = near(ref, test), near(test, ref)
    mutual = t2r[r2t] == np.arange(len(ref))
    return int((mutual & (np.abs(ref - test[r2t]) <= tol)).sum())


def audit(root, db, name):
    qrs = load_record(root, db, name, "qrs")
    has_ref = db == "ltafdb" or (root / db / f"{name}.qrsc").exists()
    sym = Counter(qrs.ann_symbol.tolist())
    beats = lambda r: r.ann_sample[np.isin(r.ann_symbol, list(BEAT_SYMBOLS))]  # noqa: E731
    row = {"record": qrs.key, "qrs_beats": len(beats(qrs)), "qrs_artifact_marks": sym["|"], "qrs_af_end_marks": sym["T"]}
    last = qrs.ann_sample[-1]
    if has_ref:
        ref = load_record(root, db, name, "atr" if db == "ltafdb" else "qrsc")
        rs = Counter(ref.ann_symbol.tolist())
        last = max(last, ref.ann_sample[-1])
        tp = match(beats(ref), beats(qrs), TOL_S * qrs.fs)
        row |= {"ref_beats": len(beats(ref)), "ref_ectopic": sum(rs[s] for s in ECTOPIC_SYMBOLS),
                "qrs_sensitivity": tp / len(beats(ref)), "qrs_ppv": tp / max(len(beats(qrs)), 1)}
    edges = np.append(qrs.rhythm_sample, last) / qrs.fs / 3600
    for lab, h in zip(qrs.rhythm_label, np.diff(edges)):
        row[f"hours_{lab}"] = row.get(f"hours_{lab}", 0) + max(h, 0)
    return row


def main():
    root = ROOT / yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())["datasets_root"]
    jobs = [(db, r) for db in ("afdb", "ltafdb") for r in record_names(root, db)]
    df = pd.DataFrame(Parallel(n_jobs=4)(delayed(audit)(root, *j) for j in jobs))
    win = pd.read_parquet(ROOT / "data/interim/thesis.parquet", columns=["record", "y"])
    ref = pd.read_parquet(ROOT / "data/interim/ref_exclude.parquet", columns=["record", "y"])
    for tag, w in (("qrs", win), ("ref", ref)):
        g = w.groupby("record").y.agg(["size", "sum"])
        df[f"windows_{tag}"] = df.record.map(g["size"]).fillna(0).astype(int)
        df[f"af_windows_{tag}"] = df.record.map(g["sum"]).fillna(0).astype(int)
    df.to_csv(ROOT / "results/e1_annotation_audit.csv", index=False)
    num = df.select_dtypes("number")
    print(num.groupby(df.record.str.split(":").str[0]).sum().T.round(1).to_string())
    cols = ["record", "qrs_beats", "ref_beats", "ref_ectopic", "qrs_sensitivity", "qrs_ppv"]
    print(df.dropna(subset=["qrs_sensitivity"]).sort_values("qrs_sensitivity")[cols].head(10).to_string())
    print(df[["qrs_sensitivity", "qrs_ppv"]].describe().round(4).to_string())


if __name__ == "__main__":
    main()

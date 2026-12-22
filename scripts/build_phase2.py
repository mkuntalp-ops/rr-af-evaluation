"""Phase 2 window tables: data/interim/phase2/<db>_w<seconds>.parquet"""

import time
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed

from rraf import cinc
from rraf.dataset import record_table, wfdb_record_table
from rraf.io import record_names

ROOT = Path(__file__).resolve().parents[1]


def wfdb_job(cfg, db, name, length):
    w = cfg["window"] | {"length_s": length}
    keep_rr = db in ("afdb", "ltafdb") and length == 60  # sequences for E10
    return wfdb_record_table(ROOT / cfg["datasets_root"], db, name, cfg["sources"][db], cfg["ectopy"], w,
                             cfg["default_rhythm"].get(db), keep_rr=keep_rr)


def cinc_job(cfg, names, labels, length):
    out = []
    for name in names:
        rec, agree, dur = cinc.detect(cfg["cinc2017"]["root"], name, labels[name])
        t = record_table(rec, "keep", cfg["window"] | {"length_s": length}, duration_s=dur)
        out.append(t.assign(qrs_agreement=agree, duration_s=dur) if len(t) else
                   pd.DataFrame({"record": [rec.key], "qrs_agreement": [agree], "duration_s": [dur], "n_rr": [0]}))
    return pd.concat(out, ignore_index=True)


def combine_dev(cfg):
    """dev_w<L>.parquet = AFDB + LTAFDB, the cross-validation input of E9 and E10."""
    d = ROOT / cfg["interim_dir"]
    for L in cfg["window_lengths"]:
        pd.concat([pd.read_parquet(d / f"{db}_w{L}.parquet") for db in ("afdb", "ltafdb")],  # Phase 1 order: same folds
                  ignore_index=True).to_parquet(d / f"dev_w{L}.parquet")


def main():
    import sys
    cfg = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
    if "--combine-only" in sys.argv:
        return combine_dev(cfg)
    out = ROOT / cfg["interim_dir"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dbs = ["ltafdb", "nsrdb", "afdb", "mitdb"]
    jobs = [(db, r, L) for db in dbs for L in cfg["window_lengths"] for r in record_names(ROOT / cfg["datasets_root"], db)]
    labels = cinc.read_labels(cfg["cinc2017"]["labels"])
    names = list(labels.index)
    chunks = [names[i:i + 250] for i in range(0, len(names), 250)]
    with Parallel(n_jobs=8) as par:
        parts = par(delayed(wfdb_job)(cfg, *j) for j in jobs)
        cparts = par(delayed(cinc_job)(cfg, c, labels, 30) for c in chunks)
    for db in dbs:
        for L in cfg["window_lengths"]:
            df = pd.concat([p for p, j in zip(parts, jobs) if j[0] == db and j[2] == L and len(p)], ignore_index=True)
            df["y"] = (df.af_fraction >= cfg["window"]["af_threshold"]).astype(int)
            df["length_s"] = L
            assert not df.duplicated(["record", "window"]).any()
            df.to_parquet(out / f"{db}_w{L}.parquet")
            print(f"{db:7s} {L:4d}s records={df.record.nunique():3d} windows={len(df):7d} AF={df.y.mean():.4f} "
                  f"unlabelled={int((df.main_rhythm == '').sum())}")
    c = pd.concat(cparts, ignore_index=True)
    rec_info = c.groupby("record")[["qrs_agreement", "duration_s"]].first()
    rec_info.to_parquet(out / "cinc2017_records.parquet")
    c = c[c.n_rr > 0].copy()
    c["y"], c["length_s"] = (c.af_fraction >= cfg["window"]["af_threshold"]).astype(int), 30
    c.to_parquet(out / "cinc2017_w30.parquet")
    print(f"cinc2017 30s records={c.record.nunique()} of {len(rec_info)} windows={len(c)} AF={c.y.mean():.4f} "
          f"labels={c.groupby('main_rhythm').record.nunique().to_dict()} "
          f"median detector agreement={rec_info.qrs_agreement.median():.3f}")
    combine_dev(cfg)
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

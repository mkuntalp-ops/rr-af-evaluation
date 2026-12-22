"""Build the window-level feature table of every arm: data/interim/<arm>.parquet."""

import time
from pathlib import Path

import pandas as pd
import yaml
from joblib import Parallel, delayed

from rraf.dataset import wfdb_record_table
from rraf.io import record_names

ROOT = Path(__file__).resolve().parents[1]


def one_record(data_root, db, name, source, rule, wcfg):
    return wfdb_record_table(data_root, db, name, source, rule, wcfg)


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())
    out = ROOT / "data/interim"
    out.mkdir(parents=True, exist_ok=True)
    root = ROOT / cfg["datasets_root"]
    # AFDB beat files label every beat 'N', so the ectopy rule cannot change them: compute once
    rule_of = {(arm, db): "keep" if db == "afdb" else a["ectopy"]
               for arm, a in cfg["arms"].items() for db in ("ltafdb", "afdb")}
    jobs = sorted({(db, r, a[db], rule_of[arm, db]) for arm, a in cfg["arms"].items()
                   for db in ("ltafdb", "afdb") for r in record_names(root, db)}, reverse=True)
    t0 = time.time()
    parts = Parallel(n_jobs=8)(delayed(one_record)(root, *j, cfg["window"]) for j in jobs)
    done = dict(zip(jobs, parts))
    for arm, a in cfg["arms"].items():
        mine = [(done[db, r, a[db], rule_of[arm, db]], (db, r))
                for db in ("afdb", "ltafdb") for r in record_names(root, db)]
        empty = [f"{db}:{r}" for p, (db, r) in mine if p.empty]
        df = pd.concat([p for p, _ in mine if not p.empty], ignore_index=True)
        df["y"] = (df.af_fraction >= cfg["window"]["af_threshold"]).astype(int)
        assert not df.duplicated(["record", "window"]).any()
        df.to_parquet(out / f"{arm}.parquet")
        n = df.groupby("db").y.agg(["size", "mean"])
        print(f"{arm:12s} records={df.record.nunique()} without windows={empty} n={len(df)} AF={df.y.mean():.4f} | " + " ".join(
            f"{d}: {int(r['size'])} ({r['mean']:.4f})" for d, r in n.iterrows())
            + f" | dfa_a2 NaN {df.dfa_a2.isna().mean():.4f} sampen NaN {df.sampen.isna().mean():.4f}")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

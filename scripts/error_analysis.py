"""E5: where the errors are. Primary arm (ref_exclude_labelled), XGB time+nonlinear.

One rule throughout (audit CODE-03): each window's out-of-fold score is averaged over the five CV
repeats and thresholded at 0.5. The per-record table, record 39, the ectopy and rhythm breakdowns and
Supplementary Figures S3-S4 all use it. Only the unlabelled-window profile reads the ref_exclude arm,
because the primary arm has no unlabelled windows.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from make_figures import load

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FEATS = ["mean_hr", "sdnn", "rmssd", "pnn50", "sampen", "permen"]


PRIMARY = "ref_exclude_labelled"


def per_record(d):
    """Per-record counts and rates under the averaged-score rule."""
    g = d.assign(tp=d.y.eq(1) & ~d.miss, fn=d.miss, fp=d.false_alarm, tn=d.y.eq(0) & ~d.false_alarm).groupby("record")
    r = g.agg(windows=("y", "size"), af_windows=("y", "sum"), tp=("tp", "sum"), fn=("fn", "sum"), fp=("fp", "sum"), tn=("tn", "sum"))
    with np.errstate(invalid="ignore", divide="ignore"):
        r["sensitivity"], r["specificity"] = r.tp / (r.tp + r.fn), r.tn / (r.tn + r.fp)
    return r.reset_index().assign(tag=PRIMARY)


def main():
    d = load(PRIMARY)
    d["miss"], d["false_alarm"] = (d.y == 1) & (d.score < 0.5), (d.y == 0) & (d.score >= 0.5)
    assert (d.main_rhythm != "").all()
    per_record(d).to_csv(RES / "e5_per_record_avgscore.csv", index=False)
    r39 = d[(d.record == "LTAFDB:39") & (d.y == 1)]
    r39.groupby("miss")[FEATS].median().to_csv(RES / "e5_record39_missed_vs_detected.csv")
    r39.groupby(r39.window // 60).agg(n=("miss", "size"), missed=("miss", "mean"), sdnn=("sdnn", "median"),
                                      pnn50=("pnn50", "median")).to_csv(RES / "e5_record39_by_hour.csv")
    neg = d[d.y == 0]
    neg.groupby(["db", "main_rhythm"]).false_alarm.agg(windows="size", rate="mean").to_csv(RES / "e5_false_alarms_by_rhythm.csv")
    lt = neg[neg.db == "ltafdb"]
    bins = pd.cut(lt.n_ectopic_ref, [-1, 0, 2, 5, 10, 1e9], labels=["0", "1-2", "3-5", "6-10", ">10"])
    lt.groupby(bins, observed=True).false_alarm.agg(windows="size", rate="mean").to_csv(RES / "e5_false_alarms_by_ectopy.csv")
    # profile of the unlabelled windows of LTAFDB record 64 (ref_exclude arm, which still contains them)
    d = load("ref_exclude")
    u = d.assign(group=d.main_rhythm.eq("").map({True: "record 64, unlabelled", False: "labelled non-AF"}).where(d.y == 0, "labelled AF"))
    u.groupby("group")[FEATS].median().to_csv(RES / "e5_unlabelled_profile.csv")
    for f in sorted(RES.glob("e5_*.csv")):
        if f.name not in ("e5_per_record.csv", "e5_per_record_avgscore.csv"):
            print(f.name, pd.read_csv(f).round(3).to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()

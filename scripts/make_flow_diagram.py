"""TRIPOD+AI item 20a: participant and window flow, counted from the data and the analysis tables.

Every number is recomputed here: records from RECORDS / REFERENCE.csv, candidate windows from the
RR series (same rules as src/rraf), kept windows from data/interim/phase2/<db>_<L>.parquet, and the
exclusions applied by scripts/run_models.py and scripts/run_external.py.
Writes results/flow_counts.csv, figures/flow_diagram.png and figures/flow_diagram.svg.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

from rraf.cinc import read_labels
from rraf.dataset import SAME_SUBJECT
from rraf.io import load_record, record_names
from rraf.rr import build_rr

ROOT = Path(__file__).resolve().parents[1]


def candidate_windows(cfg, db, name, length):
    """Windows on the record clock up to the last valid RR; the last, incomplete one is never used."""
    rec = load_record(ROOT / cfg["datasets_root"], db, name, cfg["sources"][db], cfg["default_rhythm"].get(db))
    s = build_rr(rec, cfg["ectopy"], cfg["window"]["rr_min"], cfg["window"]["rr_max"])
    return int(np.floor(s.t_end[-1] / length)) if len(s.rr) else 0


def wfdb_counts(cfg, db, length=60):
    names = record_names(ROOT / cfg["datasets_root"], db)
    keys = [f"{db.upper()}:{n}" for n in names]
    cand = {k: candidate_windows(cfg, db, n, length) for k, n in zip(keys, names)}
    t = pd.read_parquet(ROOT / cfg["interim_dir"] / f"{db}_w{length}.parquet")
    kept = t[t.main_rhythm != ""] if cfg["drop_unlabelled"] else t
    no_window = sorted(set(keys) - set(t.record))
    return {
        "source": db, "window_s": length, "records": len(keys),
        "subjects": len({SAME_SUBJECT.get(k, k) for k in keys}),
        "records_without_window": len(no_window), "records_without_window_ids": " ".join(no_window),
        "candidate_windows": sum(cand.values()),
        "excluded_lt20_rr": sum(cand.values()) - len(t),
        "excluded_unlabelled": len(t) - len(kept),
        "excluded_noisy": 0,
        "unlabelled_record_ids": " ".join(sorted(t.loc[t.main_rhythm == "", "record"].unique())),
        "analysed_records": kept.record.nunique(), "analysed_subjects": kept.subject.nunique(),
        "analysed_windows": len(kept), "analysed_af": int(kept.y.sum()), "analysed_non_af": int((kept.y == 0).sum()),
    }


def cinc_counts(cfg, length=30):
    labels = read_labels(cfg["cinc2017"]["labels"])
    info = pd.read_parquet(ROOT / cfg["interim_dir"] / "cinc2017_records.parquet")
    t = pd.read_parquet(ROOT / cfg["interim_dir"] / f"cinc2017_w{length}.parquet")
    keys = "CINC2017:" + labels.index
    cand = int((np.floor(info.duration_s / length)).sum())
    kept = t[t.main_rhythm != "NOISY"]
    return {
        "source": "cinc2017", "window_s": length, "records": len(keys), "subjects": np.nan,
        "records_without_window": len(set(keys) - set(t.record)), "records_without_window_ids": "",
        "candidate_windows": cand, "excluded_lt20_rr": cand - len(t), "excluded_unlabelled": 0,
        "excluded_noisy": len(t) - len(kept),
        "analysed_records": kept.record.nunique(), "analysed_subjects": np.nan,
        "analysed_windows": len(kept), "analysed_af": int(kept.y.sum()), "analysed_non_af": int((kept.y == 0).sum()),
        "label_counts": " ".join(f"{k}={v}" for k, v in labels.value_counts().items()),
        "records_shorter_than_window": int((np.floor(info.duration_s / length) == 0).sum()),
        "noisy_records_with_window": t.loc[t.main_rhythm == "NOISY", "record"].nunique(),
        "analysed_af_records": kept.loc[kept.main_rhythm == "AFIB", "record"].nunique(),
    }


INK, MUTED, BLUE = "#191919", "#666666", "#257de0"


def n(x):
    return f"{int(x):,}"


def box(ax, x, y, w, h, text, kind="main", size=8.5):
    import matplotlib.patches as mp
    style = {"main": dict(fc="white", ec=INK, lw=1.0, ls="-"),
             "excl": dict(fc="#f5f5f5", ec=MUTED, lw=0.9, ls=(0, (3, 2))),
             "final": dict(fc="#e8f1fc", ec=BLUE, lw=1.4, ls="-")}[kind]
    ax.add_patch(mp.FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                   transform=ax.transAxes, **style))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK if kind != "excl" else "#333333",
            transform=ax.transAxes, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))


def column(ax, c, top, cand, excl, final, use, wm=0.11, we=0.095):
    """Main boxes at c, exclusion box to the right, branching off the arrow between rows 2 and 3."""
    ys, hs = [0.80, 0.585, 0.345, 0.115], [0.11, 0.09, 0.12, 0.09]
    xe = c + wm / 2 + 0.012 + we / 2
    box(ax, c, ys[0], wm, hs[0], top)
    box(ax, c, ys[1], wm, hs[1], cand)
    box(ax, c, ys[2], wm, hs[2], final, "final")
    box(ax, c, ys[3], wm, hs[3], use, size=8)
    box(ax, xe, (ys[1] + ys[2]) / 2 - 0.005, we, 0.115, excl, "excl", size=8)
    arrow(ax, c, ys[0] - hs[0] / 2, c, ys[1] + hs[1] / 2)
    arrow(ax, c, ys[1] - hs[1] / 2, c, ys[2] + hs[2] / 2)
    arrow(ax, c, ys[2] - hs[2] / 2, c, ys[3] + hs[3] / 2)
    yb = (ys[1] + ys[2]) / 2 - 0.005
    arrow(ax, c, yb, xe - we / 2, yb)


def draw(d):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(20, 8.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    a, l, m, s, c = (d.loc[k] for k in ("afdb", "ltafdb", "mitdb", "nsrdb", "cinc2017"))
    cols = [0.075, 0.325, 0.562, 0.799]
    ax.text(0.015, 0.955, "Development (AFDB + LTAFDB)", fontsize=12, weight="bold", color=INK, transform=ax.transAxes)
    ax.text(0.27, 0.955, "External validation: the development model applied without retraining", fontsize=12,
            weight="bold", color=INK, transform=ax.transAxes)
    ax.plot([0.2575, 0.2575], [0.03, 0.97], color="#e6e6e6", lw=1.2, transform=ax.transAxes)
    unl = l.unlabelled_record_ids.replace("LTAFDB:", "")
    column(ax, cols[0],
           f"AFDB: {n(a.records)} records\nLTAFDB: {n(l.records)} records\n{n(a.subjects + l.subjects)} subjects (1 record each)",
           f"60 s windows: {n(a.candidate_windows + l.candidate_windows)}\nAFDB {n(a.candidate_windows)}, LTAFDB {n(l.candidate_windows)}",
           f"Excluded windows\n< 20 valid RR: {n(a.excluded_lt20_rr + l.excluded_lt20_rr)}\nbefore first rhythm\nlabel: {n(l.excluded_unlabelled)} (LTAFDB {unl})",
           f"Development set\n{n(a.analysed_subjects + l.analysed_subjects)} subjects, {n(a.analysed_windows + l.analysed_windows)} windows\n"
           f"AF {n(a.analysed_af + l.analysed_af)}, non-AF {n(a.analysed_non_af + l.analysed_non_af)}",
           "5×5 subject-grouped CV\n(Phases 1–3); final model\nfitted on all windows")
    column(ax, cols[1],
           f"MITDB: {n(m.records)} records\n{n(m.subjects)} subjects\n(201 and 202: same subject)",
           f"60 s windows: {n(m.candidate_windows)}",
           f"Excluded\nno window with ≥ 20\nvalid RR: records\n{m.records_without_window_ids.replace('MITDB:', '')}\n< 20 valid RR: {n(m.excluded_lt20_rr)} windows",
           f"MITDB test set\n{n(m.analysed_records)} records, {n(m.analysed_subjects)} subjects\n{n(m.analysed_windows)} windows\nAF {n(m.analysed_af)}, non-AF {n(m.analysed_non_af)}",
           "External test (E7)\nreference beats")
    column(ax, cols[2],
           f"NSRDB: {n(s.records)} records\n{n(s.subjects)} subjects\nsinus rhythm throughout",
           f"60 s windows: {n(s.candidate_windows)}",
           f"Excluded windows\n< 20 valid RR: {n(s.excluded_lt20_rr)}",
           f"NSRDB test set\n{n(s.analysed_subjects)} subjects\n{n(s.analysed_windows)} windows\nall non-AF",
           "External test (E7)\nspecificity, false alarms/24 h")
    lab = dict(kv.split("=") for kv in c.label_counts.split())
    column(ax, cols[3],
           f"CinC 2017: {n(c.records)} recordings\nAF {n(lab['AFIB'])}, normal {n(lab['N'])},\nother {n(lab['O'])}, noisy {n(lab['NOISY'])}",
           f"30 s windows: {n(c.candidate_windows)}\n({n(c.records_shorter_than_window)} recordings < 30 s)",
           f"Excluded windows\n< 20 detected RR: {n(c.excluded_lt20_rr)}\nnoisy label: {n(c.excluded_noisy)}\n({n(c.noisy_records_with_window)} recordings)",
           f"CinC test set\n{n(c.analysed_records)} recordings\n{n(c.analysed_windows)} windows\nAF {n(c.analysed_af)}, non-AF {n(c.analysed_non_af)}",
           "External test (E8)\nbeats detected (XQRS);\nsubjects not identifiable")
    ax.text(0.015, 0.012, "Window: AF if ≥ 50% of its RR intervals lie in a reference AF episode. Valid RR: 0.25–2.5 s, both beats "
            "normal (RR next to ectopy excluded). Counts recomputed from the data by scripts/make_flow_diagram.py.",
            fontsize=8, color=MUTED, transform=ax.transAxes)
    for ext in ("png", "svg"):
        fig.savefig(ROOT / f"figures/flow_diagram.{ext}", dpi=200)
    plt.close(fig)


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
    rows = [wfdb_counts(cfg, db) for db in ("afdb", "ltafdb", "mitdb", "nsrdb")] + [cinc_counts(cfg)]
    df = pd.DataFrame(rows)
    for c in ("candidate_windows", "excluded_lt20_rr", "excluded_unlabelled", "excluded_noisy", "analysed_windows"):
        assert (df[c] >= 0).all(), c
    assert (df.candidate_windows - df.excluded_lt20_rr - df.excluded_unlabelled - df.excluded_noisy
            == df.analysed_windows).all()
    df.to_csv(ROOT / "results/flow_counts.csv", index=False)
    print(df.drop(columns=["records_without_window_ids"]).T.to_string())
    draw(df.set_index("source"))


if __name__ == "__main__":
    main()

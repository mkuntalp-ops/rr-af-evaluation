"""E5 figures (Supplementary Figures S3-S4): primary arm, XGB time+nonlinear, out-of-fold score averaged
over the five CV repeats and thresholded at 0.5 (the rule of scripts/error_analysis.py)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
                     "savefig.dpi": 300})


def load(tag):
    """Features and repeat-averaged score of one prediction file. '<arm>_labelled' is the arm with the
    windows before the first rhythm label dropped, exactly as run_models.py --drop-unlabelled does."""
    arm = tag.removesuffix("_labelled")
    f = pd.read_parquet(ROOT / f"data/interim/{arm}.parquet")
    if tag != arm:
        f = f[f.main_rhythm != ""].reset_index(drop=True)
    p = pd.read_parquet(ROOT / f"data/predictions/{tag}.parquet")
    assert (f.record.values == p.record.values).all() and (f.window.values == p.window.values).all()
    f["score"] = p[[c for c in p if c.startswith("xgb|time+nonlinear|")]].mean(axis=1).to_numpy()
    return f


def record39(d):
    r = d[(d.record == "LTAFDB:39") & (d.y == 1)].copy()
    r["hour"], r["miss"] = r.window / 60, r.score < 0.5
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, height_ratios=[2, 1], layout="constrained")
    for miss, col, lab in ((False, BLUE, "Detected"), (True, ORANGE, "Missed")):
        q = r[r.miss == miss]
        a.plot(q.hour, q.pnn50, "o", ms=3.5, mew=0, alpha=0.75, color=col, label=f"{lab} ({len(q)})")
    a.set(ylabel="pNN50 (%)", ylim=(-3, 103))
    a.legend(frameon=False, ncols=2, loc="lower right", bbox_to_anchor=(1, 1), markerscale=1.8)
    a.set_title("LTAFDB record 39: windows labelled AF", loc="left", fontsize=11)
    g = r.groupby(r.window // 60).miss.agg(["mean", "size"])
    g = g[g["size"] >= 10]
    b.bar(g.index + 0.5, 100 * g["mean"], width=0.86, color=ORANGE)
    for h in g.index[g["mean"] == 0]:  # an hour with AF windows and none missed must not look like an hour without AF
        b.text(h + 0.5, 3, "0", ha="center", va="bottom", fontsize=9, color=INK)
    for h in sorted(set(range(25)) - set(g.index)):
        b.axvspan(h, h + 1, color="#efefef", lw=0)
    b.set(ylabel="Missed (%)", xlabel="Hours from start of recording", ylim=(0, 100), xlim=(0, 25))
    for ax in (a, b):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures/e5_record39.png")


def per_record():
    r = pd.read_csv(ROOT / "results/e5_per_record_avgscore.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True, layout="constrained")
    non_af = r.windows - r.af_windows
    for ax, col, keep, name in ((axes[0], "sensitivity", r.af_windows >= 10, "Sensitivity"),
                                (axes[1], "specificity", non_af >= 10, "Specificity")):
        q = r[keep].sort_values(col).reset_index(drop=True)
        ax.plot(q.index + 1, 100 * q[col], "o", ms=4.5, mew=0, color=BLUE)
        ax.axhline(100 * q[col].median(), color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(len(q), 100 * q[col].median() - 3, f"median {100 * q[col].median():.1f}%", ha="right", va="top", color=MUTED)
        for i in range(3):
            ax.annotate(q.record[i], (i + 1, 100 * q[col][i]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
        ax.set(xlabel=f"Subjects with ≥ 10 {'AF' if col == 'sensitivity' else 'non-AF'} windows\n(n = {len(q)}), worst to best", xlim=(-1, len(q) + 2), ylim=(0, 104))
        ax.set_ylabel(f"{name} (%)")
        ax.xaxis.label.set_size(9)
        ax.set_title(f"{name} per subject", loc="left", fontsize=11)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.savefig(ROOT / "figures/e5_per_record.png")


if __name__ == "__main__":
    record39(load("ref_exclude_labelled"))
    per_record()

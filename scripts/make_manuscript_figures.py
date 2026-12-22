"""Manuscript figures (English), drawn at their printed width (6.3 in) with 8-9 pt text.

Figure 1: flow of subjects and windows (results/flow_counts.csv, written by make_flow_diagram.py).
Figure 2: external tests of the models trained on AFDB + LTAFDB, then single-database models (results/phase2/e3_e4_metrics.csv;
XGBoost, time + nonlinear, threshold 0.5; window-level values with subject-clustered 95% bootstrap CIs).
Figure 3: calibration curves with subject-clustered bootstrap 95% CIs (results/review1/r2_reliability_ci.csv;
slope and intercept from results/phase3/e13_calibration_alarms.csv).
Figure 4: alarm rate and sensitivity against the threshold (results/phase3/e13_threshold_curves.csv).
Writes figures/manuscript_fig{1_flow,2_external,3_calibration,4_alarms}.png. The asterisk is explained in the legends.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.size": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
GROUPS = [
    ("AFDB + LTAFDB models", BLUE, [
        ("ext__afdb+ltafdb__mitdb__w60", "MITDB"),
        ("ext__afdb+ltafdb__nsrdb__w60", "NSRDB (no AF)"),
        ("ext__afdb+ltafdb__cinc2017__w30", "CinC 2017 (30 s model)")]),
    ("Single-database models", ORANGE, [
        ("ext__afdb__ltafdb__w60", "AFDB → LTAFDB*"),
        ("ext__ltafdb__afdb__w60", "LTAFDB → AFDB*"),
        ("ext__afdb__mitdb__w60", "AFDB → MITDB"),
        ("ext__afdb__nsrdb__w60", "AFDB → NSRDB (no AF)"),
        ("ext__afdb__cinc2017__w30", "AFDB → CinC 2017 (30 s model)")]),
]


def main():
    m = pd.read_csv(ROOT / "results/phase2/e3_e4_metrics.csv")
    m = m[(m.model == "xgb") & (m.features == "time+nonlinear")].set_index("tag")
    rows, colors, labels, ypos, heads = [], [], [], [], []
    y = 0
    for head, color, items in GROUPS:
        heads.append((y, head))
        y += 1
        for tag, label in items:
            rows.append(m.loc[tag]), colors.append(color), labels.append(label), ypos.append(y)
            y += 1
        y += 0.6
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 3.6), sharey=True, layout="constrained")
    for ax, k, title in zip(axes, ("sensitivity", "specificity", "ppv"), ("(a) Sensitivity, %", "(b) Specificity, %", "(c) PPV, %")):
        for r, c, yi in zip(rows, colors, ypos):
            defined = pd.notna(r[k]) and (r.af_windows > 0 or k == "specificity")
            if defined:
                v = 100 * r[k]
                ax.errorbar(v, yi, xerr=[[v - 100 * r[k + "_lo"]], [100 * r[k + "_hi"] - v]], fmt="o" if c == BLUE else "s", ms=4.5,
                            color=c, ecolor=c, elinewidth=1.5, capsize=0)
            else:
                ax.text(2, yi, "no AF", va="center", color=MUTED, fontsize=8)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlim(-2, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
    axes[0].set_yticks(ypos, labels, color=INK, fontsize=8)
    for yi, head in heads:
        axes[0].text(-0.02, yi, head, transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=8, color=INK, fontweight="bold")
    axes[0].set_ylim(max(ypos) + 0.8, -0.8)
    fig.get_layout_engine().set(wspace=0.05)
    fig.savefig(ROOT / "figures/manuscript_fig2_external.png", dpi=300, facecolor="white")
    print("wrote figures/manuscript_fig2_external.png")


CAL = [("ref_exclude_labelled", "(a) Cross-validation, repeat 1"), ("ext__afdb__ltafdb__w60", "(b) AFDB → LTAFDB*"),
       ("ext__ltafdb__afdb__w60", "(c) LTAFDB → AFDB*"), ("ext__afdb+ltafdb__mitdb__w60", "(d) AFDB+LTAFDB → MITDB"),
       ("ext__afdb+ltafdb__cinc2017__w30", "(e) AFDB+LTAFDB (30 s) → CinC 2017")]


def calibration_figure():
    rel = pd.read_csv(ROOT / "results/review1/r2_reliability_ci.csv")
    tab = pd.read_csv(ROOT / "results/phase3/e13_calibration_alarms.csv").set_index("tag")
    fig, axes = plt.subplots(3, 2, figsize=(6.3, 7.1), layout="constrained")
    for ax, (tag, name) in zip(axes.flat, CAL):
        r = rel[rel.tag == tag]
        flat = (r.hi - r.lo) < 1e-9
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.vlines(r.mean_p[~flat], r.lo[~flat], r.hi[~flat], color=BLUE, lw=1.4, alpha=0.55)
        ax.plot(r.mean_p, r.observed, "-", color=BLUE, lw=1.6)
        ax.scatter(r.mean_p[~flat], r.observed[~flat], s=26, color=BLUE, edgecolor="white", linewidth=1, zorder=3, clip_on=False)
        # every window in the bin had the same label: the bootstrap has no spread, so no interval is drawn
        ax.scatter(r.mean_p[flat], r.observed[flat], s=30, facecolor="white", edgecolor=BLUE, linewidth=1.5, zorder=3, clip_on=False)
        m = tab.loc[tag]
        ax.text(0.04, 0.96, f"slope {m.slope:.2f}\nintercept {m.citl:+.2f}".replace("-", "−"), va="top", fontsize=8, color=MUTED, transform=ax.transAxes,
                bbox=dict(fc="white", ec="none", pad=1), zorder=4)
        ax.set_title(name, loc="left", fontsize=9, color=INK)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("Predicted probability", color=MUTED, fontsize=8)
        ax.set_ylabel("Observed AF fraction", color=MUTED, fontsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    key = axes.flat[-1]
    key.axis("off")
    key.plot([0.04, 0.14], [0.93, 0.93], color=MUTED, lw=1, ls=(0, (3, 3)))
    key.text(0.17, 0.93, "perfect calibration", va="center", fontsize=8, color=INK)
    key.vlines(0.1, 0.62, 0.78, color=BLUE, lw=1.4, alpha=0.55)
    key.text(0.17, 0.70, "95% CI, bootstrap over subjects\n(recordings for CinC 2017)", va="center", fontsize=8, color=INK)
    key.scatter(0.1, 0.46, s=30, facecolor="white", edgecolor=BLUE, linewidth=1.5)
    key.text(0.17, 0.46, "no interval: every window in\nthe bin had the same label", va="center", fontsize=8, color=INK)
    key.text(0.04, 0.2, "*Both databases are in the primary\nmodel's development data", fontsize=8, color=MUTED)
    key.set_xlim(0, 1), key.set_ylim(0, 1)
    fig.savefig(ROOT / "figures/manuscript_fig3_calibration.png", dpi=300, facecolor="white")
    print("wrote figures/manuscript_fig3_calibration.png")


def flow_figure():
    d = pd.read_csv(ROOT / "results/flow_counts.csv").set_index("source")
    a, l, m, s, c = (d.loc[k] for k in ("afdb", "ltafdb", "mitdb", "nsrdb", "cinc2017"))
    k = lambda x: f"{int(x):,}"
    lab = dict(kv.split("=") for kv in c.label_counts.split())
    # record 107 has no valid RR interval, so none of its windows is a candidate; all candidate windows of record 232
    # are excluded (results/review1/r2_lost_window_reconciliation.csv, m1_lost_windows_by_record.csv)
    assert m.records_without_window_ids.split() == ["MITDB:107", "MITDB:232"]
    cols = [
        ("Development", f"AFDB: {k(a.records)} records\nLTAFDB: {k(l.records)} records\n{k(a.subjects + l.subjects)} subjects",
         f"{k(a.candidate_windows + l.candidate_windows)} windows (60 s)",
         f"< 20 valid RR: {k(a.excluded_lt20_rr + l.excluded_lt20_rr)}\nbefore first rhythm\nlabel: {k(l.excluded_unlabelled)}",
         f"{k(a.analysed_subjects + l.analysed_subjects)} subjects\n{k(a.analysed_windows + l.analysed_windows)} windows\nAF {k(a.analysed_af + l.analysed_af)}\nnon-AF {k(a.analysed_non_af + l.analysed_non_af)}"),
        ("Test: MITDB", f"{k(m.records)} records\n{k(m.subjects)} subjects", f"{k(m.candidate_windows)} windows (60 s)\n(none in record 107)",
         f"< 20 valid RR: {k(m.excluded_lt20_rr)}\n(incl. all of\nrecord 232)",
         f"{k(m.analysed_records)} records\n{k(m.analysed_subjects)} subjects\n{k(m.analysed_windows)} windows\nAF {k(m.analysed_af)}\nnon-AF {k(m.analysed_non_af)}"),
        ("Test: NSRDB", f"{k(s.records)} records\n{k(s.subjects)} subjects", f"{k(s.candidate_windows)} windows (60 s)",
         f"< 20 valid RR: {k(s.excluded_lt20_rr)}",
         f"{k(s.analysed_subjects)} subjects\n{k(s.analysed_windows)} windows\nall non-AF"),
        ("Test: CinC 2017", f"{k(c.records)} recordings\nAF {k(lab['AFIB'])}, normal {k(lab['N'])}\nother {k(lab['O'])}, noisy {k(lab['NOISY'])}",
         f"{k(c.candidate_windows)} windows (30 s)\n({k(c.records_shorter_than_window)} recordings\n< 30 s)",
         f"< 20 RR found: {k(c.excluded_lt20_rr)}\nnoisy label: {k(c.excluded_noisy)}",
         f"{k(c.analysed_records)} recordings\n{k(c.analysed_windows)} windows\nAF {k(c.analysed_af)}\nnon-AF {k(c.analysed_non_af)}")]
    fig = plt.figure(figsize=(6.3, 4.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 4), ax.set_ylim(0, 1), ax.axis("off")
    ys, hs = [0.82, 0.60, 0.365, 0.11], [0.15, 0.14, 0.15, 0.18]
    looks = [dict(fc="white", ec=INK, lw=0.9), dict(fc="white", ec=INK, lw=0.9), dict(fc="#f5f5f5", ec=MUTED, lw=0.9, ls=(0, (3, 2))),
             dict(fc="#e8f1fc", ec=BLUE, lw=1.3)]
    for i, (head, *texts) in enumerate(cols):
        x = i + 0.5
        ax.text(x, 0.955, head, ha="center", va="center", fontsize=9, fontweight="bold", color=INK)
        for j, (y, h, t, look) in enumerate(zip(ys, hs, texts, looks)):
            # excluded windows branch off to the right of the main flow (candidate -> analysed)
            left = x - 0.32 if j == 2 else x - 0.46
            ax.add_patch(plt.Rectangle((left, y - h / 2), x + 0.46 - left, h, **look))
            ax.text((left + x + 0.46) / 2, y, ("Excluded windows\n" if j == 2 else "") + t, ha="center", va="center",
                    fontsize=7.5 if j == 2 else 8, color=INK, linespacing=1.25)
        arrow = dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8)
        ax.annotate("", (x, ys[1] + hs[1] / 2), (x, ys[0] - hs[0] / 2), arrowprops=arrow)
        ax.annotate("", (x - 0.4, ys[3] + hs[3] / 2), (x - 0.4, ys[1] - hs[1] / 2), arrowprops=arrow)
        ax.annotate("", (x - 0.32, ys[2]), (x - 0.4, ys[2]), arrowprops=arrow)
    fig.savefig(ROOT / "figures/manuscript_fig1_flow.png", dpi=300, facecolor="white")
    print("wrote figures/manuscript_fig1_flow.png")


def alarm_figure():
    t = pd.read_csv(ROOT / "results/phase3/e13_threshold_curves.csv")
    cv, ns = t[t.tag == "ref_exclude_labelled"], t[t.tag == "ext__afdb+ltafdb__nsrdb__w60"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), layout="constrained")
    axes[0].plot(cv.threshold, cv.episodes_per_24h, color=BLUE, lw=1.6, label="Cross-validation")
    axes[0].plot(ns.threshold, ns.episodes_per_24h, color=ORANGE, lw=1.6, ls="--", label="NSRDB (no AF)")
    axes[0].set_yscale("log")
    axes[0].set_yticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    axes[0].minorticks_off()
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].plot(cv.threshold, 100 * cv.sensitivity, color=BLUE, lw=1.6)
    axes[1].set_ylim(np.floor(100 * cv.sensitivity.min()) - 0.5, 100.3)
    axes[1].set_yticks(range(88, 101, 2))
    for ax, title in zip(axes, ("(a) Episodes per 24 h of non-AF time", "(b) Sensitivity, %")):
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.axvline(0.5, color=MUTED, lw=1, ls=":")
        ax.set_xlabel("Decision threshold", color=MUTED, fontsize=8)
        ax.tick_params(colors=MUTED)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
    fig.savefig(ROOT / "figures/manuscript_fig4_alarms.png", dpi=300, facecolor="white")
    print("wrote figures/manuscript_fig4_alarms.png")


if __name__ == "__main__":
    flow_figure()
    main()
    calibration_figure()
    alarm_figure()

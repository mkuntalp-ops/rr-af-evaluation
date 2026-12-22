"""E13: calibration, decision curves and alarm burden, from saved predictions only.

Score: XGBoost, time+nonlinear, first CV repeat (or the single external run). The 0.5 threshold
stays the operating point; curves over other thresholds are descriptive and select nothing.

Alarm episodes: consecutive non-AF windows of one record flagged as AF form one episode (a gap in
window indices ends it). Rate = episodes / non-AF hours, scaled to 24 h. CIs: subject-clustered
bootstrap (2000 draws, seed 0). Calibration intercept (slope fixed at 1) and slope come from a
logistic fit of the outcome on logit(p), p clipped to [1e-6, 1 - 1e-6].
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from rraf.metrics import cluster_weights, percentile_ci
from rraf.runinfo import run_info

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
NAMES = {"ref_exclude_labelled": "Development CV (AFDB+LTAFDB)", "ext__afdb__ltafdb__w60": "AFDB → LTAFDB",
         "ext__ltafdb__afdb__w60": "LTAFDB → AFDB", "ext__afdb+ltafdb__mitdb__w60": "→ MITDB",
         "ext__afdb+ltafdb__nsrdb__w60": "→ NSRDB", "ext__afdb+ltafdb__cinc2017__w30": "→ CinC 2017 (30 s)"}


def logistic(x, y, w, offset_only=False, iters=25, return_converged=False):
    """Weighted logistic fit of y on x by Newton. offset_only: intercept with x as offset (slope 1).

    return_converged: also return whether the Newton step fell below 1e-10 within iters steps. A fit
    that does not converge (one class only, or complete separation) has no finite estimate.
    """
    X = np.ones((len(x), 1)) if offset_only else np.column_stack([np.ones(len(x)), x])
    off = x if offset_only else 0.0
    b = np.zeros(X.shape[1])
    converged = False
    for _ in range(iters):
        eta = X @ b + off
        with np.errstate(over="ignore"):  # exp overflows only when a fit diverges; such fits are flagged as not converged
            p = 1 / (1 + np.exp(-eta))
        g = X.T @ (w * (y - p))
        H = (X * (w * p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(H + 1e-12 * np.eye(len(b)), g)
        b += step
        if np.abs(step).max() < 1e-10:
            converged = True
            break
    return (b, converged) if return_converged else b


def calibration_fit(lp, y, w):
    """(intercept with slope fixed at 1, slope); NaN where the weighted data hold one class or a fit
    does not converge (audit CODE-04: such bootstrap draws used to enter the percentile interval)."""
    pos = w @ y
    if pos <= 0 or pos >= w.sum():
        return np.nan, np.nan
    (a, ok_a), (b, ok_b) = logistic(lp, y, w, True, return_converged=True), logistic(lp, y, w, return_converged=True)
    return (a[0] if ok_a else np.nan), (b[1] if ok_b else np.nan)


def calibration(y, p, cluster, w_boot):
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    names, c = np.unique(cluster, return_inverse=True)

    def fit(wc):
        return calibration_fit(lp, y, wc[c].astype(float))

    point = fit(np.ones(len(names)))
    boot = np.array([fit(wc) for wc in w_boot])
    return {"citl": point[0], "citl_lo": percentile_ci(boot[:, 0])[0], "citl_hi": percentile_ci(boot[:, 0])[1],
            "slope": point[1], "slope_lo": percentile_ci(boot[:, 1])[0], "slope_hi": percentile_ci(boot[:, 1])[1],
            "calibration_valid_draws": int(np.isfinite(boot).all(axis=1).sum())}


def episodes(df, flag):
    """Per record: number of runs of consecutive flagged non-AF windows."""
    d = df.assign(f=flag & (df.y == 0)).sort_values(["record", "window"])
    start = d.f & ~(d.f.shift(fill_value=False) & (d.record == d.record.shift()) & (d.window == d.window.shift() + 1))
    return start.groupby(d.record).sum()


def alarm_burden(df, score, thr, length_s, cluster_of_record, w_boot, names):
    neg_hours = (df.y == 0).groupby(df.record).sum() * length_s / 3600
    ep = episodes(df, score >= thr).reindex(neg_hours.index, fill_value=0)
    fa = ((score >= thr) & (df.y == 0)).groupby(df.record).sum().reindex(neg_hours.index, fill_value=0)
    cl = cluster_of_record.reindex(neg_hours.index)
    by = pd.DataFrame({"ep": ep, "fa": fa, "h": neg_hours, "c": cl}).groupby("c").sum().reindex(names, fill_value=0)
    rate = lambda col, w: 24 * (w @ by[col].to_numpy()) / (w @ by.h.to_numpy())
    one = np.ones(len(names))
    out = {}
    for col, key in (("ep", "episodes_per_24h"), ("fa", "false_windows_per_24h")):
        lo, hi = percentile_ci(rate(col, w_boot))
        out |= {key: rate(col, one), f"{key}_lo": lo, f"{key}_hi": hi}
    # Audit CODE-02: a subject with no non-AF time cannot raise a false alarm. Proportions, the
    # per-subject median and IQR all use the subjects at risk (non-AF time > 0) as denominator.
    risk = by[by.h > 0]
    per = 24 * risk.ep / risk.h
    out |= {"subjects": len(names), "subjects_at_risk": len(risk), "subjects_with_episode": int((risk.ep > 0).sum()),
            "episodes_per_24h_subject_q1": float(per.quantile(0.25)),
            "episodes_per_24h_subject_median": float(per.median()), "episodes_per_24h_subject_q3": float(per.quantile(0.75)),
            "non_af_hours": float(by.h.sum())}
    return out


def setting(path, cfg):
    df = pd.read_parquet(ROOT / path)
    tag = Path(path).stem
    s = df[f"{cfg['e13']['score']}|0"].to_numpy(float)
    y = df.y.to_numpy(int)
    length = float(df.length_s.iloc[0]) if "length_s" in df else 60.0
    cluster = (df.subject if "subject" in df else df.record).to_numpy()
    names = np.unique(cluster)
    w = cluster_weights(len(names), cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
    rec2cl = pd.Series(cluster, index=df.record).groupby(level=0).first()
    thr = cfg["threshold"]
    row = {"tag": tag, "windows": len(df), "af_windows": int(y.sum()), "prevalence": y.mean(), "mean_p": s.mean(),
           "brier": np.mean((s - y) ** 2)}
    if 0 < y.sum() < len(y):
        row |= calibration(y, s, cluster, w)
    row |= alarm_burden(df, s, thr, length, rec2cl, w, names)
    # reliability table
    b = np.clip((s * cfg["e13"]["calibration_bins"]).astype(int), 0, cfg["e13"]["calibration_bins"] - 1)
    rel = pd.DataFrame({"bin": b, "p": s, "y": y}).groupby("bin").agg(n=("y", "size"), mean_p=("p", "mean"), observed=("y", "mean")).reset_index()
    rel.insert(0, "tag", tag)
    # threshold curves: decision curve at the data's own prevalence, sens/spec and alarm episodes
    lo, hi, step = cfg["e13"]["decision_curve_thresholds"]
    curve = []
    neg_hours = (y == 0).sum() * length / 3600
    for t in np.round(np.arange(lo, hi + step / 2, step), 4):
        f = s >= t
        tp, fp = int((f & (y == 1)).sum()), int((f & (y == 0)).sum())
        n = len(y)
        curve.append({"tag": tag, "threshold": t, "sensitivity": tp / y.sum() if y.sum() else np.nan,
                      "specificity": 1 - fp / (y == 0).sum(), "net_benefit": tp / n - fp / n * t / (1 - t),
                      "treat_all": y.mean() - (1 - y.mean()) * t / (1 - t),
                      "episodes_per_24h": 24 * episodes(df, f).sum() / neg_hours})
    return row, rel, pd.DataFrame(curve)


def what_if(metrics, prevalences):
    rows = []
    for _, r in metrics.iterrows():
        for pi in prevalences:
            se, sp = r.sensitivity, r.specificity
            if np.isnan(se):
                continue
            rows.append({"tag": r.tag, "assumed_prevalence": pi, "sensitivity": se, "specificity": sp,
                         "ppv": se * pi / (se * pi + (1 - sp) * (1 - pi)), "npv": sp * (1 - pi) / (sp * (1 - pi) + (1 - se) * pi)})
    return pd.DataFrame(rows)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figures(rel, curves, table):
    show = [t for t in NAMES if t in set(rel.tag) and t != "ext__afdb+ltafdb__nsrdb__w60"]
    fig, axes = plt.subplots(1, len(show), figsize=(2.6 * len(show), 3.0), sharey=True, layout="constrained")
    for ax, t in zip(axes, show):
        r = rel[rel.tag == t]
        ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.plot(r.mean_p, r.observed, "-o", color=BLUE, lw=2, ms=4)
        m = table.set_index("tag").loc[t]
        ax.set_title(NAMES[t], loc="left", fontsize=9.5, color=INK)
        ax.text(0.04, 0.96, f"slope {m.slope:.2f}\nintercept {m.citl:+.2f}", va="top", fontsize=8, color=MUTED, transform=ax.transAxes)
        ax.set_xlim(0, 1), ax.set_ylim(0, 1)
        ax.set_xlabel("Predicted probability", color=MUTED, fontsize=8.5)
        style(ax)
    axes[0].set_ylabel("Observed AF fraction", color=MUTED, fontsize=8.5)
    fig.savefig(ROOT / "figures/e13_calibration.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    short = {"ref_exclude_labelled": "Development CV", "ext__afdb+ltafdb__cinc2017__w30": "CinC 2017, 30 s"}
    for ax, t in zip(axes, short):
        c = curves[curves.tag == t]
        ax.axhline(0, color=MUTED, lw=1)
        ax.plot(c.threshold, c.treat_all, color=ORANGE, lw=2)
        ax.plot(c.threshold, c.net_benefit, color=BLUE, lw=2)
        top = c.net_benefit.max()
        ylo = -0.05 * max(top, 0.05)
        ax.set_ylim(ylo, top * 1.15)
        # label the model curve at its last point inside the axes (audit CODE-10: at threshold 0.99 the
        # CinC 2017 curve lies below the lower limit, which hid the label)
        vis = c[c.net_benefit >= ylo]
        ax.text(vis.threshold.iloc[-1], vis.net_benefit.iloc[-1] + 0.03 * top, "Model", color=INK, fontsize=8.5, ha="right")
        i = int(np.argmin(np.abs(c.treat_all.to_numpy() - 0.5 * top)))
        ax.text(c.threshold.iloc[i] + 0.02, c.treat_all.iloc[i], "Treat all", color=INK, fontsize=8.5, ha="left", va="center")
        ax.text(0.98, 0.01 * top, "Treat none", color=MUTED, fontsize=8.5, ha="right", va="bottom")
        ax.set_title(f"{short[t]}, AF prevalence {table.set_index('tag').loc[t].prevalence:.0%}", loc="left", fontsize=10, color=INK)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Threshold probability", color=MUTED)
        style(ax)
    axes[0].set_ylabel("Net benefit (per window)", color=MUTED)
    fig.savefig(ROOT / "figures/e13_decision_curve.png", dpi=200, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for t, color, label in (("ref_exclude_labelled", BLUE, "Development CV"), ("ext__afdb+ltafdb__nsrdb__w60", ORANGE, "NSRDB (no AF)")):
        c = curves[curves.tag == t]
        axes[0].plot(c.threshold, c.episodes_per_24h, color=color, lw=2)
        y12 = c.episodes_per_24h[c.threshold.round(2) == 0.12].iloc[0]
        axes[0].text(0.13, y12 * (1.12 if t == "ref_exclude_labelled" else 0.88), label, color=INK, fontsize=8.5,
                     va="bottom" if t == "ref_exclude_labelled" else "top")
    c = curves[curves.tag == "ref_exclude_labelled"]
    axes[1].plot(c.threshold, 100 * c.sensitivity, color=BLUE, lw=2)
    for ax in axes:
        ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.set_xlabel("Threshold probability", color=MUTED)
        style(ax)
    axes[0].set_yscale("log")
    axes[0].set_title("False alarm episodes per 24 h of non-AF rhythm", loc="left", fontsize=10, color=INK)
    axes[1].set_title("Window sensitivity %, development CV", loc="left", fontsize=10, color=INK)
    fig.savefig(ROOT / "figures/e13_alarm_burden.png", dpi=200, facecolor="white")
    plt.close(fig)


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase3.yaml").read_text())
    res = ROOT / cfg["results_dir"]
    paths = cfg["e13"]["settings"]
    info = run_info(ROOT, [ROOT / p for p in paths])
    out = Parallel(n_jobs=6)(delayed(setting)(p, cfg) for p in paths)
    table = pd.DataFrame([o[0] for o in out])
    rel = pd.concat([o[1] for o in out])
    curves = pd.concat([o[2] for o in out])
    table.to_csv(res / "e13_calibration_alarms.csv", index=False)
    rel.to_csv(res / "e13_reliability.csv", index=False)
    curves.to_csv(res / "e13_threshold_curves.csv", index=False)
    at = curves[curves.threshold.round(4) == cfg["threshold"]][["tag", "sensitivity", "specificity"]]
    what_if(at, cfg["e13"]["assumed_prevalence"]).to_csv(res / "e13_what_if_prevalence.csv", index=False)
    (res / "run_phase3_clinical.json").write_text(json.dumps(info, indent=1))
    figures(rel, curves, table)
    pd.set_option("display.width", 250)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

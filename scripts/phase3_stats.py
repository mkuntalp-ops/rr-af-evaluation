"""E11-E12: paired, subject-clustered bootstrap comparisons of ROC-AUC, and the equivalence test.

Plan and margin: configs/phase3.yaml (written before this script was run). For each contrast both
arms are scored on the same windows; one set of bootstrap weights over subjects is shared, so the
difference is paired. Cross-validation repeats are averaged inside every draw.

p values from the bootstrap distribution of the difference D*:
  two-sided (H0: D = 0): 2 * min(P(D* <= 0), P(D* >= 0))
  TOST (H0: |D| >= margin): max(P(D* <= -margin), P(D* >= margin))
These are percentile-bootstrap approximations; with 2000 draws the smallest non-zero value is 0.001
(two-sided) and 0.0005 (TOST). Draws with an undefined AUC (no AF in the draw) are dropped.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from rraf.metrics import ClusterAUC, cluster_weights, percentile_ci
from rraf.runinfo import run_info

ROOT = Path(__file__).resolve().parents[1]


def boot_auc(df, cols, cluster, w):
    """Mean over repeats of the AUC in every draw, plus the point estimate."""
    aucs = [ClusterAUC(df.y, df[c].astype(float), cluster) for c in cols]
    return np.mean([a() for a in aucs]), np.mean([a(w) for a in aucs], axis=0)


def contrast(df, a, b, label, cfg, margin):
    """AUC(a) - AUC(b); a and b are column prefixes 'model|features'."""
    cluster = (df.subject if "subject" in df else df.record).to_numpy()
    n = len(np.unique(cluster))
    w = cluster_weights(n, cfg["bootstrap"]["n"], cfg["bootstrap"]["seed"])
    ca = [c for c in df if c.rsplit("|", 1)[0] == a]
    cb = [c for c in df if c.rsplit("|", 1)[0] == b]
    assert ca and len(ca) == len(cb), (a, b, ca, cb)
    pa, ba = boot_auc(df, ca, cluster, w)
    pb, bb = boot_auc(df, cb, cluster, w)
    d = ba - bb
    d = d[np.isfinite(d)]  # audit CODE-04: a draw without both classes has no AUC; drop it from every summary
    lo95, hi95 = percentile_ci(d, 0.95)
    lo90, hi90 = percentile_ci(d, 0.90)
    # draws in the relevant tail; (k + 1) / (B + 1) keeps a bootstrap p value away from zero
    # (Davison and Hinkley 1997, section 4.2; Phipson and Smyth 2010)
    k2 = int(min(np.sum(d <= 0), np.sum(d >= 0)))
    kt = int(max(np.sum(d <= -margin), np.sum(d >= margin)))
    p2, ptost = min(1.0, 2 * (k2 + 1) / (len(d) + 1)), (kt + 1) / (len(d) + 1)
    return {"contrast": label, "a": a, "b": b, "repeats": len(ca), "clusters": n, "windows": len(df),
            "auc_a": pa, "auc_b": pb, "delta": pa - pb, "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90,
            "p_two_sided": p2, "p_tost": ptost, "tail_two_sided": k2, "tail_tost": kt, "valid_draws": len(d),
            "superior": lo95 > 0, "equivalent": (lo90 > -margin) and (hi90 < margin),
            "b_non_inferior": hi90 < margin}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase3.yaml").read_text())
    e = cfg["e12"]
    margin = e["margin_auc"]
    res = ROOT / cfg["results_dir"]
    res.mkdir(parents=True, exist_ok=True)
    rows, inputs = [], []

    def load(path):
        inputs.append(ROOT / path)
        return pd.read_parquet(ROOT / path)

    full, time = "{}|time+nonlinear", "{}|time"
    p = e["primary"]
    rows.append({"family": "primary", "source": p["predictions"],
                 **contrast(load(p["predictions"]), full.format(p["model"]), time.format(p["model"]), "nonlinear added", cfg, margin)})
    for s in e["secondary"]:
        rows.append({"family": "secondary", "source": s["predictions"],
                     **contrast(load(s["predictions"]), full.format(s["model"]), time.format(s["model"]), "nonlinear added", cfg, margin)})
    # alpha2 sensitivity: same windows and folds as the primary file
    sens_path = "data/predictions/ref_exclude_labelled_alpha2.parquet"
    base, sens = load(p["predictions"]), load(sens_path)
    assert (base.record.values == sens.record.values).all() and (base.window.values == sens.window.values).all()
    both = pd.concat([base, sens.filter(like="|")], axis=1)
    for m in e["alpha2_sensitivity"]["models"]:
        rows.append({"family": "alpha2", "source": sens_path,
                     **contrast(both, f"{m}|time+nonlinear-alpha2", f"{m}|time", "nonlinear without alpha2 added", cfg, margin)})
        rows.append({"family": "alpha2", "source": sens_path,
                     **contrast(both, f"{m}|time+nonlinear", f"{m}|time+nonlinear-alpha2", "alpha2 added", cfg, margin)})
    # E10 comparison, with a test (E11)
    dl = "data/predictions/phase2/dl__dev_w60_labelled.parquet"
    rows.append({"family": "dl", "source": dl,
                 **contrast(load(dl), "cnn_bilstm|rr_sequence", "xgb|time+nonlinear", "CNN+BiLSTM vs XGBoost", cfg, margin)})
    out = pd.DataFrame(rows)
    sec = out.family == "secondary"
    out["p_two_sided_holm"] = np.nan
    out.loc[sec, "p_two_sided_holm"] = holm(out.loc[sec, "p_two_sided"])
    out["p_tost_holm"] = np.nan
    out.loc[sec, "p_tost_holm"] = holm(out.loc[sec, "p_tost"])
    out.to_csv(res / "e11_e12_contrasts.csv", index=False)
    (res / "run_phase3_stats.json").write_text(json.dumps({"margin_auc": margin, **run_info(ROOT, inputs)}, indent=1))
    pd.set_option("display.width", 250)
    print(out[["family", "source", "a", "delta", "lo95", "hi95", "lo90", "hi90", "p_two_sided", "p_tost", "superior", "equivalent", "b_non_inferior"]]
          .assign(source=lambda d: d.source.str.split("/").str[-1].str[:-8]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

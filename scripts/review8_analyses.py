"""Descriptive checks prompted by review round 8. Plan: configs/review8.yaml (post hoc; saved predictions only).

Outputs (results/review8/):
  cv_repeat_ranges.csv      calibration and false-alarm episodes in each of the five cross-validation repeats
  score_extremeness.csv     share of scores changed by clipping at 1e-6 and mean p(1 - p), by setting
  false_alarm_shares.csv    false-positive windows by rhythm label (LTAFDB -> AFDB; flutter in CV and on MITDB)
  bootstrap_draws.csv       MITDB draws without an AF subject, and the PPV lower bound with such draws kept or dropped
  subjects_with_af.csv      subjects with AF and non-AF windows, by development database
Run: uv run python scripts/review8_analyses.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import counts_metrics  # noqa: E402
from phase3_clinical import calibration_fit, episodes  # noqa: E402

from rraf.metrics import cluster_weights, percentile_ci  # noqa: E402
from rraf.runinfo import run_info  # noqa: E402

CFG = yaml.safe_load((ROOT / "configs/review8.yaml").read_text())
BOOT = yaml.safe_load((ROOT / "configs/phase1.yaml").read_text())["bootstrap"]
RES, THR, SCORE = ROOT / CFG["results_dir"], CFG["threshold"], "xgb|time+nonlinear"
DEV = "data/predictions/ref_exclude_labelled.parquet"
EXT = {t: f"data/predictions/phase2/ext__{t}.parquet" for t in
       ("afdb__ltafdb__w60", "ltafdb__afdb__w60", "afdb+ltafdb__mitdb__w60", "afdb__mitdb__w60", "afdb+ltafdb__cinc2017__w30")}
KEEP = "data/predictions/review1/r1_primary__mitdb_keep.parquet"
KEEP_KEEP = "data/predictions/review1/r1_keep__mitdb_keep.parquet"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def repeat_ranges(d):
    y, hours = d.y.to_numpy(int), (d.y == 0).sum() / 60
    rows = []
    for c in [c for c in d if c.rsplit("|", 1)[0] == SCORE]:
        s = d[c].to_numpy(float)
        a, b = calibration_fit(logit(s), y, np.ones(len(y)))
        rows.append({"repeat": int(c.rsplit("|", 1)[1]) + 1, "citl": a, "slope": b,
                     "episodes_per_24h": 24 * episodes(d, s >= THR).sum() / hours})
    return pd.DataFrame(rows)


def draws(path, col=f"{SCORE}|0"):
    """MITDB: PPV interval as published (PPV = 0 in draws with false positives but no AF subject) and with those draws dropped."""
    d = pd.read_parquet(ROOT / path)
    names, c = np.unique(d.subject, return_inverse=True)
    w = cluster_weights(len(names), BOOT["n"], BOOT["seed"])
    p, y = d[col].to_numpy(float) >= THR, d.y.to_numpy(int)
    n = np.array([np.bincount(c, m, len(names)) for m in (p & (y == 1), p & (y == 0), ~p & (y == 0), ~p & (y == 1))]) @ w.T
    no_af = n[0] + n[3] == 0
    ppv = counts_metrics(*n)["ppv"]
    return {"source": path, "draws": BOOT["n"], "subjects": len(names), "af_subjects": int((np.bincount(c, y) > 0).sum()),
            "draws_without_af": int(no_af.sum()), "ppv_lo_kept": percentile_ci(ppv)[0], "ppv_lo_dropped": percentile_ci(ppv[~no_af])[0],
            "ppv_hi_kept": percentile_ci(ppv)[1], "ppv_hi_dropped": percentile_ci(ppv[~no_af])[1]}


def main():
    RES.mkdir(parents=True, exist_ok=True)
    dev = pd.read_parquet(ROOT / DEV)
    ext = {t: pd.read_parquet(ROOT / p) for t, p in EXT.items()}
    repeat_ranges(dev).to_csv(RES / "cv_repeat_ranges.csv", index=False)

    rows = []
    for t, d in {"ref_exclude_labelled": dev, **{f"ext__{t}": d for t, d in ext.items() if t != "afdb__mitdb__w60"}}.items():
        s = d[f"{SCORE}|0"].to_numpy(float)
        rows.append({"tag": t, "min": s.min(), "max": s.max(), "share_changed_by_clip_1e-6": np.mean((s < 1e-6) | (s > 1 - 1e-6)),
                     "mean_p_times_1_minus_p": np.mean(s * (1 - s)), "observed_minus_mean_p": d.y.mean() - s.mean()})
    pd.DataFrame(rows).to_csv(RES / "score_extremeness.csv", index=False)

    rows = []
    for name in ("ltafdb__afdb__w60", "afdb__mitdb__w60", "afdb+ltafdb__mitdb__w60"):
        d = ext[name][ext[name].y == 0]
        g = d.assign(fp=d[f"{SCORE}|0"] >= THR).groupby("main_rhythm").fp.agg(windows="size", fp="sum").reset_index()
        rows.append(g.assign(setting=name, share_of_fp=g.fp / g.fp.sum()))
    cv = pd.read_csv(ROOT / "results/e5_false_alarms_by_rhythm.csv")
    cv = cv[cv.db == "afdb"].assign(setting="cv_afdb_mean_of_5_repeats", fp=lambda q: (q.rate * q.windows).round().astype(int))
    rows.append(cv.assign(share_of_fp=cv.fp / cv.fp.sum())[["main_rhythm", "windows", "fp", "setting", "share_of_fp"]])
    pd.concat(rows).to_csv(RES / "false_alarm_shares.csv", index=False)

    pd.DataFrame([draws(p) for p in (EXT["afdb+ltafdb__mitdb__w60"], EXT["afdb__mitdb__w60"], KEEP, KEEP_KEEP)]).to_csv(RES / "bootstrap_draws.csv", index=False)
    g = dev.groupby(["db", "record"]).y.agg(["sum", "size"]).reset_index()
    g.assign(af=g["sum"] > 0, non_af=g["sum"] < g["size"]).groupby("db")[["af", "non_af"]].sum().assign(
        subjects=g.groupby("db").size()).reset_index().to_csv(RES / "subjects_with_af.csv", index=False)
    inputs = [ROOT / p for p in (DEV, *EXT.values(), KEEP, KEEP_KEEP)]
    (RES / "run_review8.json").write_text(json.dumps(run_info(ROOT, inputs), indent=1))
    for f in sorted(RES.glob("*.csv")):
        print(f"\n{f.name}\n{pd.read_csv(f).to_string(index=False)}")


if __name__ == "__main__":
    main()

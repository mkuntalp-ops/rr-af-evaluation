"""TRIPOD+AI item 20c: predictor and outcome distributions, development vs evaluation data.

Each external test set is compared with the data its model was trained on, within class (AF and
non-AF), because AF prevalence differs between sets. Reported per feature: missing %, median and
IQR, and the standardised mean difference (SMD, pooled SD) against the training data.
All 16 HRV features and the RR count per window are described; '*' marks the model's 13 features.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.colors import LinearSegmentedColormap

from rraf.features import ALL_FEATURES, FEATURE_SETS
from rraf.runinfo import run_info

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_external import load  # noqa: E402

COLS = ["n_rr", *ALL_FEATURES]
MODEL = set(FEATURE_SETS["time+nonlinear"])
# (test set, training sets, window length): the E6-E8 pairs
PAIRS = [("ltafdb", ["afdb"], 60), ("afdb", ["ltafdb"], 60), ("mitdb", ["afdb", "ltafdb"], 60),
         ("nsrdb", ["afdb", "ltafdb"], 60), ("cinc2017", ["afdb", "ltafdb"], 30)]
LABEL = {"ltafdb": "LTAFDB vs AFDB", "afdb": "AFDB vs LTAFDB", "mitdb": "MITDB vs dev",
         "nsrdb": "NSRDB vs dev", "cinc2017": "CinC vs dev (30 s)"}


NICE = {"n_rr": "RR intervals per window", "mean_rr": "Mean RR", "mean_hr": "Mean heart rate", "sdnn": "SDNN", "rmssd": "RMSSD",
        "pnn50": "pNN50", "sd1": "SD1", "sd2": "SD2", "sd1_sd2": "SD1/SD2", "sampen": "Sample entropy", "permen": "Permutation entropy",
        "dfa_a1": "DFA α1", "dfa_a2": "DFA α2", "higuchi": "Higuchi dimension", "lf": "LF power", "hf": "HF power", "lf_hf": "LF/HF"}
SPARSE = 30  # fewer defined windows than this in the test class: value shown as sparse, without colour


def describe(x):
    v = x.dropna()
    return {"n": len(x), "missing_pct": 100 * x.isna().mean(), "median": v.median(), "q1": v.quantile(0.25),
            "q3": v.quantile(0.75), "mean": v.mean(), "sd": v.std(ddof=1)}


def main():
    cfg = yaml.safe_load((ROOT / "configs/phase2.yaml").read_text())
    res = ROOT / "results/phase3"
    info = run_info(ROOT, sorted((ROOT / cfg["interim_dir"]).glob("*_w[36]0.parquet")))
    rows = []
    for test_db, train_dbs, L in PAIRS:
        test = load(cfg, test_db, L)
        train = pd.concat([load(cfg, d, L) for d in train_dbs], ignore_index=True)
        for y, cls in ((1, "AF"), (0, "non-AF")):
            a, b = train[train.y == y], test[test.y == y]
            if not len(b):
                continue
            for f in COLS:
                da, db = describe(a[f]), describe(b[f])
                pooled = np.sqrt((da["sd"] ** 2 + db["sd"] ** 2) / 2)
                rows.append({"comparison": LABEL[test_db], "test": test_db, "train": "+".join(train_dbs), "length_s": L,
                             "class": cls, "feature": f, "in_model": f in MODEL,
                             **{f"train_{k}": v for k, v in da.items()}, **{f"test_{k}": v for k, v in db.items()},
                             "smd": (db["mean"] - da["mean"]) / pooled if pooled > 0 else np.nan})
        rows.append({"comparison": LABEL[test_db], "test": test_db, "train": "+".join(train_dbs), "length_s": L, "class": "all",
                     "feature": "AF prevalence", "train_mean": train.y.mean(), "test_mean": test.y.mean(),
                     "train_n": len(train), "test_n": len(test)})
    out = pd.DataFrame(rows)
    out.to_csv(res / "tripod20c_feature_distributions.csv", index=False)
    (res / "run_compare_distributions.json").write_text(json.dumps(info, indent=1))
    feat = out[out.feature != "AF prevalence"]
    smd = feat.pivot_table(index="feature", columns=["comparison", "class"], values="smd", sort=False).reindex(COLS)
    miss = feat.pivot_table(index="feature", columns=["comparison", "class"], values=["train_missing_pct", "test_missing_pct"], sort=False)
    defined = feat.assign(k=(feat.test_n * (1 - feat.test_missing_pct / 100)).round()).pivot_table(
        index="feature", columns=["comparison", "class"], values="k", sort=False).reindex(index=COLS, columns=smd.columns)
    figure(smd, defined)
    write_md(out, smd)
    print(smd.round(2).to_string())


def figure(smd, defined):
    # the reverse E6 pair is the exact sign flip of the forward one (pooled SD is symmetric): keep it out of the figure
    smd = smd.drop(columns=LABEL["afdb"], level=0)
    defined = defined[smd.columns]
    sparse = (defined > 0) & (defined < SPARSE)
    cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
    lim = 1.5
    fig, ax = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
    im = ax.imshow(smd.mask(sparse).to_numpy(float).clip(-lim, lim), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(smd.shape[0]):
        for j in range(smd.shape[1]):
            v = smd.iat[i, j]
            if sparse.iat[i, j]:
                ax.text(j, i, f"sparse (n = {int(defined.iat[i, j])})", ha="center", va="center", fontsize=8, color="#666666")
            elif pd.notna(v):
                ax.text(j, i, "0.00" if abs(v) < 0.005 else f"{v:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=8.5, color="#191919" if abs(v) < 1.1 else "white")
            else:
                ax.text(j, i, "undefined", ha="center", va="center", fontsize=8, color="#666666")
    ax.set_xticks(range(smd.shape[1]), [f"{c.replace(' (30 s)', '').replace(' vs ', chr(10) + 'vs ')}{'†' if c == LABEL['ltafdb'] else ''}\n{k}{' (30 s)' if '30 s' in c else ''}" for c, k in smd.columns], fontsize=8, color="#191919")
    ax.set_yticks(range(smd.shape[0]), [f"{NICE[f]}{' *' if f in MODEL else ''}" for f in smd.index], fontsize=9, color="#191919")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(smd.shape[1] + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(smd.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
    cb.set_label("SMD (test − training) / pooled SD, colour scale ±1.5", fontsize=8.5, color="#666666")
    cb.outline.set_visible(False)
    ax.set_title("Within-class feature shift between training and evaluation databases  (* = in model)",
                 loc="left", fontsize=10, color="#191919")
    fig.savefig(ROOT / "figures/tripod20c_feature_shift.png", dpi=300, facecolor="white")


def write_md(out, smd):
    prev = out[out.feature == "AF prevalence"]
    feat = out[out.feature != "AF prevalence"]
    md = ["# Öznitelik ve çıktı dağılımları: geliştirme vs değerlendirme (TRIPOD+AI 20c)", "",
          "`scripts/compare_distributions.py` ile üretildi; tam tablo `results/phase3/tripod20c_feature_distributions.csv`. "
          "Her dış test, modelinin eğitildiği veriyle sınıf içinde karşılaştırıldı. SMD = (test − eğitim ortalaması) / birleşik SS; "
          "|SMD| > 0,5 belirgin kayma sayılabilir. Uç değerli öznitelikler (lf_hf gibi) için SMD'yi medyan ve IQR ile birlikte okuyun.",
          "", "![Öznitelik kayması](../figures/tripod20c_feature_shift.png)", "",
          "## Çıktı (AF yaygınlığı)", "", "| Karşılaştırma | Eğitim pencere | Eğitim AF % | Test pencere | Test AF % |", "|---|---|---|---|---|"]
    for _, r in prev.iterrows():
        md.append(f"| {r.comparison} | {int(r.train_n)} | {100 * r.train_mean:.1f} | {int(r.test_n)} | {100 * r.test_mean:.1f} |")
    md += ["", "## Modeldeki öznitelikler: medyan [IQR], eksik %", ""]
    for comp, g in feat[feat.in_model | (feat.feature == "n_rr")].groupby("comparison", sort=False):
        md += [f"### {comp}", "", "| Öznitelik | Sınıf | Eğitim medyan [IQR] | Test medyan [IQR] | Eksik % eğitim / test | SMD |", "|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            md.append(f"| {r.feature} | {r['class']} | {r.train_median:.3g} [{r.train_q1:.3g}, {r.train_q3:.3g}] | "
                      f"{r.test_median:.3g} [{r.test_q1:.3g}, {r.test_q3:.3g}] | {r.train_missing_pct:.1f} / {r.test_missing_pct:.1f} | {r.smd:+.2f} |")
        md.append("")
    (ROOT / "docs/feature_distributions.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
